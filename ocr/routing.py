"""Route whole pages separately from the low-level RapidOCR crop adapter."""

import os

H1_ENGINE = "h1_v2"
H1_MODEL = "TongGuOCR Stage 3 (H1-v2)"
H1_DETECTOR = "deim-s-1024x1024-261124.onnx"


def configured_engine(backend=None):
    """Explicit layout selection wins. An explicit legacy adapter stays opt-in."""
    mode = os.getenv("TCM_OCR_LAYOUT_ENGINE", "").strip().lower().replace("-", "_")
    if mode and mode not in ("legacy", "v2", H1_ENGINE):
        raise ValueError("TCM_OCR_LAYOUT_ENGINE must be h1_v2, legacy or v2")
    adapter = (backend or os.getenv("TCM_OCR_BACKEND", "")).strip().lower()
    if adapter == "stub":
        return "legacy"
    if mode:
        return mode
    return H1_ENGINE if adapter in ("", H1_ENGINE, "h1-v2") else "legacy"
