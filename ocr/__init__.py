# -*- coding: utf-8 -*-
"""ocr —— ① 古籍页图像 → 带 bbox 的 OCRResult（版面 / 识别 / 表格 / 归一化 / 流水线）。"""

__all__ = ["run_ocr"]


def __getattr__(name):
    if name == "run_ocr":
        from .pipeline import run_ocr

        globals()[name] = run_ocr
        return run_ocr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
