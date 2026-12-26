import math


def view_sizes(w, h):
    if type(w) is not int or type(h) is not int or min(w, h) <= 0:
        raise ValueError("invalid physical column size")
    scale = 64 / w
    valid = math.ceil(h * scale)
    return scale, valid, math.ceil(valid / 32) * 32


def prepare(image, col):
    import numpy as np
    from PIL import Image

    w, h = col["width"], col["height"]
    forward = np.asarray(col["forward"], dtype=np.float64)
    inverse = np.asarray(col["inverse"], dtype=np.float64)
    if (
        forward.shape != (3, 3)
        or inverse.shape != (3, 3)
        or not np.isfinite(forward).all()
        or not np.isfinite(inverse).all()
        or not np.allclose(forward @ inverse, np.eye(3), rtol=1e-5, atol=1e-5)
        or abs(inverse[2, 2]) < 1e-12
    ):
        raise ValueError("invalid column transform")
    coeff = tuple((inverse / inverse[2, 2]).flat[:8])
    crop = image.transform(
        (w, h), Image.Transform.PERSPECTIVE, coeff, resample=Image.Resampling.BICUBIC, fillcolor=255
    )
    gray = image.transform(
        (w, h),
        Image.Transform.PERSPECTIVE,
        coeff,
        resample=Image.Resampling.BILINEAR,
        fillcolor=255,
    )
    scale, valid, height = view_sizes(w, h)
    scaled = crop.transform(
        (64, valid),
        Image.Transform.AFFINE,
        (1 / scale, 0, 0, 0, h / valid, 0),
        resample=Image.Resampling.BICUBIC,
        fillcolor=255,
    )
    padded = Image.new("L", (64, height), 255)
    padded.paste(scaled, (0, 0))
    return np.asarray(padded, dtype=np.uint8), np.asarray(gray, dtype=np.uint8), valid
