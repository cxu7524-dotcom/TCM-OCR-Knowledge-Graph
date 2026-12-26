"""工作图只提供版面证据。所有裁片、半叶与矫正矩阵都沿用原图坐标。"""

import cv2


def fit_size(width, height, limit):
    if not limit or max(width, height) <= limit:
        return width, height
    scale = limit / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def working_image(image, limit):
    h, w = image.shape[:2]
    size = fit_size(w, h, limit)
    return image if size == (w, h) else cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def source_groups(stage8, original, work):
    """只投影供列恢复使用的四类框，原始 Stage 8 诊断量始终保留工作图尺度。"""
    w, h = original
    ww, wh = work
    records = []
    for item in stage8.get("records", []):
        record = {"group_id": item["group_id"], "pending_reasons": item.get("pending_reasons")}
        for key in ("group_bbox", "main_bbox", "right_bbox", "left_bbox"):
            box = item.get(key)
            if box is not None:
                # 左闭右开边界，保留浮点精度。长宽分别取整后，两轴比例可能略有差异。
                x, y, r, b = box
                record[key] = [x*w/ww, y*h/wh, r*w/ww, b*h/wh]
        records.append(record)
    return {"records": records}
