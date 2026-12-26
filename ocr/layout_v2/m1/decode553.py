import numpy as np

_TYPES = (None, "main", "double", "single_unknown")


def decode(probs):
    """Decode row probabilities in BLANK, main, double, single_unknown order."""
    if not isinstance(probs, np.ndarray) or probs.ndim != 2 or probs.shape[1] != 4:
        raise ValueError("probs must be a numpy array with shape (rows, 4)")
    if not np.issubdtype(probs.dtype, np.number) or np.issubdtype(probs.dtype, np.complexfloating):
        raise ValueError("probs must contain real probabilities")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("probabilities must be finite and between 0 and 1")
    if not np.allclose(probs.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("each row of probs must sum to 1")
    if len(probs) == 0:
        return []

    values = probs.astype(np.float64, copy=False)
    padded = np.pad(values, ((1, 1), (0, 0)), mode="edge")
    smoothed = (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4
    labels = smoothed.argmax(axis=1)
    original = values.argmax(axis=1)
    # Preserve isolated, strongly supported single- and double-track runs.
    start = 0
    while start < len(original):
        end = start + 1
        while end < len(original) and original[end] == original[start]:
            end += 1
        label = int(original[start])
        if label in (2, 3) and end - start <= 2 and np.all(values[start:end, label] >= 0.9):
            labels[start:end] = label
        start = end

    result = []
    start = 0
    while start < len(labels):
        end = start + 1
        while end < len(labels) and labels[end] == labels[start]:
            end += 1
        label = int(labels[start])
        if label:
            result.append(
                {
                    "type": _TYPES[label],
                    "y0": start,
                    "y1": end,
                    "confidence": float(values[start:end, label].mean()),
                }
            )
        start = end
    return result
