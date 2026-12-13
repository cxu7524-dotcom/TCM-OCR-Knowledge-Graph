"""Conservative, review-only candidates for small parallel text at a large segment tail."""
import cv2
import numpy as np


def _ink_runs(mask, x, y):
    runs = []
    for row_index, row in enumerate(mask):
        edges = np.diff(np.pad(row.astype(np.int8), (1, 1)))
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            runs.append([y + row_index, x + int(start), x + int(end)])
    return runs


def crop_tail_track(image, track):
    """Return the original pixels assigned to a track on a paper-coloured background."""
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or not image.size:
        raise ValueError('invalid image')
    def integers(values, length):
        return (isinstance(values, (list, tuple)) and len(values) == length
                and all(isinstance(v, int) and not isinstance(v, bool) for v in values))

    if not isinstance(track, dict) or not integers(track.get('bbox'), 4):
        raise ValueError('invalid track bbox')
    x, y, X, Y = track['bbox']
    h, w = image.shape[:2]
    if not (0 <= x < X <= w and 0 <= y < Y <= h):
        raise ValueError('track bbox outside image')
    runs = track.get('ink_runs')
    if not isinstance(runs, list) or not runs:
        raise ValueError('invalid ink runs')
    previous = None
    for run in runs:
        if not integers(run, 3):
            raise ValueError('invalid ink run')
        row, start, end = run
        if not (y <= row < Y and x <= start < end <= X):
            raise ValueError('ink run outside track bbox')
        if previous is not None and (row < previous[0] or
                                     (row == previous[0] and start < previous[1])):
            raise ValueError('unordered or overlapping ink runs')
        previous = (row, end)

    paper = np.median(image, axis=(0, 1)).astype(image.dtype)
    result = np.empty_like(image[y:Y, x:X])
    result[...] = paper
    for row, start, end in runs:
        result[row-y, start-x:end-x] = image[row, start:end]
    return result


def add_tail_tracks(image, regions):
    h, w = image.shape[:2]
    for r in regions:
        r.pop('tail_tracks', None)
        if r.get('source') != 'formal_segment' or r.get('region_type') != 'large':
            continue
        bands = r.get('bands') or []
        if len(bands) < 2:
            continue
        try:
            x, y, X, Y = map(int, bands[-1])
            px, py, pX, pY = map(int, bands[-2])
            rx, ry, rX, rY = map(int, r['bbox'])
        except (TypeError, ValueError, KeyError):
            continue
        if not (0 <= rx <= x < X <= rX <= w and 0 <= ry <= y < Y <= rY <= h
                and rx <= px < pX <= rX and ry <= py < pY <= y):
            continue
        width, height = X-x, Y-y
        if width < 20 or height < 1.05*(pX-px) or height < 1.3*(pY-py):
            continue
        crop = image[y:Y, x:X]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        if int(gray.max())-int(gray.min()) < 22:
            continue
        _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        clean = np.zeros_like(ink)
        for i in range(1, n):
            a, b, cw, ch, area = stats[i]
            if area < max(4, width*height*.00025):
                continue
            if ch > .65*height and cw < .08*width:
                continue
            clean[labels == i] = 1
        profile = clean.sum(axis=0).astype(float)
        size = max(3, int(width*.035) | 1)
        smooth = np.convolve(profile, np.ones(size)/size, mode='same')
        lo, hi = int(.27*width), int(.73*width)
        if hi <= lo:
            continue
        seam = lo + int(np.argmin(smooth[lo:hi]))
        peak_l, peak_r = max(smooth[:seam], default=0), max(smooth[seam:], default=0)
        if min(peak_l, peak_r) < .10*height or smooth[seam] > .35*min(peak_l, peak_r):
            continue
        shared_rows = np.any(clean[:, :seam], axis=1) & np.any(clean[:, seam:], axis=1)
        if np.any(shared_rows):
            shared_profile = clean[shared_rows].sum(axis=0).astype(float)
            shared_smooth = np.convolve(shared_profile, np.ones(size)/size, mode='same')
            seam = lo + int(np.argmin(shared_smooth[lo:hi]))

        # Keep each component intact; a substantial component on both sides
        # is evidence of a single glyph, rather than two separable tracks.
        sides = [np.zeros_like(clean), np.zeros_like(clean)]
        ambiguous = False
        for i in range(1, n):
            a, b, cw, ch, area = stats[i]
            if area < max(4, width*height*.00025) or (ch > .65*height and cw < .08*width):
                continue
            component = labels == i
            left = int(np.count_nonzero(component[:, :seam]))
            right = int(area) - left
            if cw > .4*width and min(left, right) >= .15*area:
                ambiguous = True
                break
            sides[0 if right > left else 1][component] = 1
        if ambiguous:
            continue
        boxes = []
        for side in sides:
            yy, xx = np.nonzero(side)
            if not len(xx):
                break
            bx, by, bX, bY = int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1
            if (bY-by < .55*(pY-py) or bX-bx < .12*width or
                    len(xx) < .025*width*height):
                break
            boxes.append([x+bx, y+by, x+bX, y+bY])
        if len(boxes) != 2:
            continue
        heights = [q[3]-q[1] for q in boxes]
        if min(heights) < .45*max(heights):
            continue
        evidence = {'method':'tail_ink_projection_v1', 'band':list(bands[-1]),
                    'preceding_band':list(bands[-2]), 'valley_page_x':x+seam}
        r['tail_tracks'] = [dict(side=side, bbox=box, coordinate_basis='page_pixels',
                                 ink_runs=_ink_runs(mask, x, y),
                                 evidence=evidence.copy(), requires_manual_review=True)
                            for side, box, mask in zip(('right','left'), boxes, sides)]
