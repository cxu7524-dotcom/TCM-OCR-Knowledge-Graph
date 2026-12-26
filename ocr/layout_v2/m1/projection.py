import math


def _dimensions(col):
    return col["image_width"], col["image_height"]


def project(col, segments, valid):
    if valid <= 0 or col["height"] <= 0 or col["width"] <= 0:
        raise ValueError("invalid column or valid height")
    w, h = _dimensions(col)
    matrix = col["inverse"]
    result = [{"region_id": col["id"], "region_type": "column", "bbox": list(col["box"])}]
    scale_y = valid / col["height"]
    for i, segment in enumerate(segments):
        kind = segment["type"]
        if kind not in ("main", "double", "single_unknown"):
            raise ValueError("invalid decoded type")
        y0, y1 = segment["y0"] / scale_y, segment["y1"] / scale_y
        if not (math.isfinite(y0) and math.isfinite(y1) and y0 < y1):
            raise ValueError("invalid decoded interval")
        points, denominators = [], []
        for x, y in ((0, y0), (col["width"], y0), (col["width"], y1), (0, y1)):
            v = [sum(matrix[row][j] * a for j, a in enumerate((x, y, 1))) for row in range(3)]
            denominators.append(v[2])
            if not all(math.isfinite(z) for z in v) or v[2] == 0:
                raise ValueError("invalid projection")
            points.append((v[0] / v[2], v[1] / v[2]))
        if min(denominators) < 0 < max(denominators):
            raise ValueError("projection crosses horizon")
        box = [
            max(0, min(w, min(p[0] for p in points))),
            max(0, min(h, min(p[1] for p in points))),
            max(0, min(w, max(p[0] for p in points))),
            max(0, min(h, max(p[1] for p in points))),
        ]
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("projected region outside image or empty")
        result.append(
            {
                "region_id": col["id"] + "#" + str(i),
                "region_type": kind,
                "bbox": box,
                "confidence": segment["confidence"],
            }
        )
    return result
