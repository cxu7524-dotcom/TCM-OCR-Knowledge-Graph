import math


def reject(w: float, h: float, page_height: float) -> bool:
    """仅按物理高度比和高宽比判断是否隔离。"""
    wf = float(w)
    hf = float(h)
    pf = float(page_height)
    if wf == 0:
        ratio = math.inf if hf > 0 else -math.inf
    else:
        ratio = hf / wf
    return hf > 1.25 * pf or ratio > 64.0
