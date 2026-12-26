# -*- coding: utf-8 -*-
"""
app/config.py —— 全项目唯一配置入口

设计约定：
  1. 所有路径、后端开关、阈值集中在本文件；其他模块一律 `from app.config import CONFIG`。
  2. 不写死绝对路径：一切以 PROJECT_ROOT（本文件上一级）为基准推导。
  3. LLM 默认关闭。cloud 模式使用服务端环境变量中的 API Key 和 HTTPS 地址。
  4. 环境变量覆盖：统一前缀 TCM_，便于不改动源码即可切换后端 / 端口。
     例如：TCM_LLM_BACKEND=ollama、TCM_OCR_BACKEND=rapidocr、TCM_PORT=8100。
  5. 整页 OCR 默认使用 h1_v2，失败时明确报错。TCM_OCR_LAYOUT_ENGINE 支持 legacy 和 v2。
     显式设置 TCM_OCR_BACKEND=rapidocr 且未选整页路径时沿用旧版。

TODO（下一阶段）：
  - 接入本地 LLM 后补充模型健康检查与超时重试策略。
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

# 项目根目录：app/config.py → 上一级即仓库根
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env(key: str, default: str) -> str:
    """读取 TCM_ 前缀环境变量，空值视为未设置。"""
    return os.environ.get("TCM_" + key, default) or default


def _mixed_columns_mode() -> str:
    mode = _env("OCR_MIXED_COLUMNS", "off").strip().lower()
    return mode if mode in {"off", "shadow", "on"} else "off"


def _env_bool(key: str, default: bool) -> bool:
    raw = _env(key, "1" if default else "0").strip().lower()
    return raw in {"1", "true", "yes", "on", "y"}


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env(key, str(default)))
    except ValueError:
        return default


# 识别模型自动探测候选（按优先级）。路径相对 PROJECT_ROOT，模型权重不进仓库。
REC_MODEL_CANDIDATES = ("模型权重/PP-OCRv5_server_rec_official.onnx", "模型权重/ch_PP-OCRv5_rec_mobile.onnx")
# 包内自带的后备模型（rapidocr-onnxruntime 分发，简体 ch_PP-OCRv3_rec）
BUNDLED_REC_MODEL = "ch_PP-OCRv3_rec（rapidocr 包内简体）"


def _resolve_rec_model() -> tuple:
    """识别模型三级回退：环境变量 → 本地 v5 探测 → 包内 v3。

    返回 (模型路径, 来源标记)。模型路径为空表示用 rapidocr 包内简体 v3。
    只做路径探测，不加载模型、不下载任何权重。
    """
    env = (os.environ.get("TCM_OCR_REC_MODEL", "") or "").strip()
    if env:
        return env, "env"
    for rel in REC_MODEL_CANDIDATES:
        if (PROJECT_ROOT / rel).is_file():
            return rel, "auto"
    return "", "bundled"


_REC_MODEL_PATH, _REC_MODEL_SOURCE = _resolve_rec_model()


DET_MODEL_CANDIDATES = ("模型权重/PP-OCRv5_server_det_official.onnx", "模型权重/PP-OCRv5_server_det.onnx")
BUNDLED_DET_MODEL = "ch_PP-OCRv4_det_infer.onnx（rapidocr 包内默认）"


def _resolve_det_model() -> tuple[str, str]:
    """检测模型三级回退：环境变量 → 本地 v5 探测 → 包内 v4。"""
    try:
        raw = (os.environ.get("TCM_OCR_DET_MODEL", "") or "").strip()
        if raw.lower() == "bundled":
            return "", "bundled"
        if raw and raw.lower() != "auto":
            return raw, "env"
        # 2026-12-10 A/B: v5 server det regressed 温疫方論/思濟堂方書 CER and
        # increased CPU latency ~50%; keep bundled v4 unless explicitly opted in.
        # Set TCM_OCR_DET_MODEL=auto or TCM_OCR_DET_AUTO=1 to probe local v5.
        if raw.lower() != "auto" and not _env_bool("OCR_DET_AUTO", False):
            return "", "bundled"
        for rel in DET_MODEL_CANDIDATES:
            if (PROJECT_ROOT / rel).is_file():
                return rel, "auto"
        model_dir = PROJECT_ROOT / "模型权重"
        if model_dir.is_dir():
            for match in sorted(model_dir.glob("PP-OCRv5_server_det*.onnx")):
                if match.is_file():
                    return f"模型权重/{match.name}", "auto"
    except Exception:
        pass
    return "", "bundled"


_DET_MODEL_PATH, _DET_MODEL_SOURCE = _resolve_det_model()


DEIM_DET_CANDIDATES = ("模型权重/deim-s-1024x1024-261124.onnx",)


def _resolve_deim_det_model() -> tuple[str, str]:
    """Resolve an explicitly configured or locally available DEIM model."""
    try:
        raw = (os.environ.get("TCM_OCR_DEIM_DET_MODEL", "") or "").strip()
        if raw.lower() in {"off", "none", "disabled"}:
            return "", "disabled"
        if raw:
            return raw, "env"
        for rel in DEIM_DET_CANDIDATES:
            if (PROJECT_ROOT / rel).is_file():
                return rel, "auto"
        model_dir = PROJECT_ROOT / "模型权重"
        if model_dir.is_dir():
            for match in sorted(model_dir.glob("deim*.onnx")):
                if match.is_file():
                    return f"模型权重/{match.name}", "auto"
    except Exception:
        pass
    return "", "missing"


_DEIM_DET_PATH, _DEIM_DET_SOURCE = _resolve_deim_det_model()


def _resolve_det_backend() -> str:
    raw = (os.environ.get("TCM_OCR_DET_BACKEND", "") or "").strip().lower()
    if raw:
        return raw
    # 2026-12-10 68-page A/B: DEIMv2 for framed books; RapidOCR v4 elsewhere.
    if _DEIM_DET_PATH:
        return "ndlocr_deimv2"
    return "rapidocr"


@dataclass(frozen=True)
class PathConfig:
    """目录与文件位置。所有目录在首次运行时由 app/store.py 幂等创建。"""

    root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    samples_dir: Path = PROJECT_ROOT / "data" / "samples"
    annotation_dir: Path = PROJECT_ROOT / "data" / "annotation"
    demo_dir: Path = PROJECT_ROOT / "data" / "demo"
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads"
    store_dir: Path = PROJECT_ROOT / "data" / "store"
    reports_dir: Path = PROJECT_ROOT / "data" / "reports"
    db_path: Path = PROJECT_ROOT / "data" / "store" / "tcm.sqlite3"
    web_dir: Path = PROJECT_ROOT / "app" / "web"
    eval_dir: Path = PROJECT_ROOT / "eval"
    imports_dir: Path = PROJECT_ROOT / "data" / "store" / "imports"

    def ensure_dirs(self) -> None:
        """幂等建目录，可反复调用。"""
        for p in (
            self.data_dir, self.samples_dir, self.annotation_dir, self.demo_dir,
            self.uploads_dir, self.store_dir, self.imports_dir, self.reports_dir, self.web_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class OcrConfig:
    """OCR 配置。

    backend 可选：
      rapidocr  —— 旧流程与局部识别适配器。整页默认路径由 ocr.routing 决定。
      paddleocr —— 可选替代实现，需自行安装对应包。
      stub      —— 不加载任何模型，返回带完整结构的示例结果（演示 / 无依赖环境）。
    auto_fallback=True 时，声明的后端依赖不可用会自动降级到 stub 并显式标注。
    """

    vlm_review_enabled: bool = _env_bool("OCR_VLM_REVIEW", False)
    vlm_review_max_per_page: int = _env_int("OCR_VLM_MAX_PER_PAGE", 8)
    vlm_review_pad_x: int = _env_int("OCR_VLM_PAD_X", 8)
    vlm_review_pad_y: int = _env_int("OCR_VLM_PAD_Y", 16)
    vlm_review_min_conf: float = _env_float("OCR_VLM_MIN_CONF", 0.70)
    vlm_review_timeout: int = _env_int("OCR_VLM_TIMEOUT", 60)
    vlm_review_workers: int = _env_int("OCR_VLM_WORKERS", 4)
    vlm_review_cache_dir: str = _env("OCR_VLM_CACHE_DIR", "data/store/vlm_cache")
    backend: str = _env("OCR_BACKEND", "rapidocr")
    det_backend: str = _resolve_det_backend()
    deim_det_model: str = _DEIM_DET_PATH
    deim_det_model_source: str = _DEIM_DET_SOURCE
    deim_conf_thresh: float = _env_float("OCR_DEIM_CONF", 0.25)
    deim_iou_thresh: float = _env_float("OCR_DEIM_IOU", 0.50)
    deim_overlap_thresh: float = _env_float("OCR_DEIM_OVERLAP", 0.85)
    lang: str = _env("OCR_LANG", "ch")
    # 低置信过滤阈值。早期实测：默认 0.50 会把表格页 score≈0.37~0.47 的
    # 真实单元格全部剔除，导致结构还原失真；调整为 0.35 并在报告中登记该差异。
    min_conf: float = _env_float("OCR_MIN_CONF", 0.35)
    # 检测阶段阈值（下调以提升方剂表小单元格召回，均为本地推理参数）
    det_box_thresh: float = _env_float("OCR_BOX_THRESH", 0.30)
    det_text_score: float = _env_float("OCR_TEXT_SCORE", 0.35)
    auto_fallback: bool = _env_bool("OCR_AUTO_FALLBACK", True)
    vertical_layout: bool = _env_bool("OCR_VERTICAL_LAYOUT", True)
    table_enabled: bool = _env_bool("OCR_TABLE_ENABLED", True)
    normalize_enabled: bool = _env_bool("OCR_NORMALIZE_ENABLED", True)
    # 字形纠错层：只做上下文可判定的纠错，可整体关闭（TCM_OCR_CORRECT=0）
    correct_enabled: bool = _env_bool("OCR_CORRECT", True)
    ctc_rerank: bool = _env_bool("OCR_CTC_RERANK", True)
    # 竖排逐列检测（P1）：竖排页先切列再逐列识别；=0 时完全回到整页识别，便于 A/B
    vertical_split: bool = _env_bool("OCR_VERTICAL_SPLIT", True)
    # 2026-12-05：经 8 部医书跨书回归晋升默认；TCM_OCR_FRAME_ISOLATE=0 可关闭。
    frame_isolate: bool = _env_bool("OCR_FRAME_ISOLATE", True)
    cross_column_split: bool = _env_bool("OCR_CROSS_COL_SPLIT", True)
    remove_grid: bool = _env_bool("OCR_REMOVE_GRID", False)
    strip_kunten: bool = _env_bool("OCR_STRIP_KUNTEN", False)
    # Soft show-through suppression defaults on; set TCM_OCR_DESHOWTHROUGH=0 to disable.
    deshowthrough: bool = _env_bool("OCR_DESHOWTHROUGH", True)
    # 实验性小字证据：默认关闭，保留原 OCR 与方剂抽取作为可回退基线。
    small_columns_enabled: bool = _env_bool("OCR_SMALL_COLUMNS", False)
    # 仅小字右轨低置信时使用官方 server 识别器；默认关闭，不替换整页模型。
    small_columns_server_enabled: bool = _env_bool("OCR_SMALL_COLUMNS_SERVER", False)
    # 双轨小字（阶段七）：默认开启，作为**并列证据**挂在 OCRResult 上，不替换正文。
    #   TCM_OCR_DUAL_TRACK=0            关闭 → status=not_run
    #   TCM_OCR_DUAL_TRACK_MODE=live    按阶段 4 现算搜索区域（默认 auto 同 live）
    #   TCM_OCR_DUAL_TRACK_MODE=replay  回放冻结的 stage4 search_regions.json
    #   TCM_OCR_DUAL_TRACK_MODE=off     等同关闭（不尝试运行）
    character_coverage_enabled: bool = _env_bool("OCR_CHARACTER_COVERAGE", False)
    character_regions_enabled: bool = _env_bool("OCR_CHARACTER_REGIONS", False)
    character_count_enabled: bool = _env_bool("OCR_CHARACTER_COUNT", False)
    character_alignment_enabled: bool = _env_bool("OCR_CHARACTER_ALIGNMENT", False)
    character_ctc_budget: int = _env_int("OCR_CHARACTER_CTC_BUDGET", 4)
    character_ctc_seconds: float = _env_float("OCR_CHARACTER_CTC_SECONDS", 3.0)
    character_reread_enabled: bool = _env_bool("OCR_CHARACTER_REREAD", False)
    character_alt_model: str = _env("OCR_CHARACTER_ALT_MODEL", "")
    character_max_areas: int = _env_int("OCR_CHARACTER_MAX_AREAS", 8)
    character_max_calls: int = _env_int("OCR_CHARACTER_MAX_CALLS", 24)
    character_max_seconds: float = _env_float("OCR_CHARACTER_MAX_SECONDS", 5.0)
    col_seg_jiazhu: bool = _env_bool("OCR_COL_SEG_JIAZHU", True)
    col_seg_jiazhu_scale: float = _env_float("OCR_COL_SEG_JIAZHU_SCALE", 2.0)
    col_seg_jiazhu_thin: str = _env("OCR_COL_SEG_JIAZHU_THIN", "none")
    # DEIMv2 same-column large + dual-track narrow-box pairing and reassembly; TCM_OCR_DEIM_JIAZHU_PAIR=0 disables for A/B.
    deim_jiazhu_pair: bool = _env_bool("OCR_DEIM_JIAZHU_PAIR", True)
    mixed_columns: str = _mixed_columns_mode()
    mixed_columns_max_calls: int = _env_int("OCR_MIXED_COLUMNS_MAX_CALLS", 24)
    mixed_columns_max_seconds: float = _env_float("OCR_MIXED_COLUMNS_MAX_SECONDS", 4.0)
    merge_jiazhu: bool = _env_bool("OCR_MERGE_JIAZHU", False)
    dual_track_enabled: bool = _env_bool("OCR_DUAL_TRACK", True)
    dual_track_mode: str = _env("OCR_DUAL_TRACK_MODE", "auto")
    # 成对确认用哪个检测器（阶段八新增）：
    #   stage5 —— 默认，阶段五逐窗字形状态机（冻结基线）
    #   stage8 —— 阶段八修正版：列槽周期切分 + 子框裁到槽内 + 按墨迹收紧 x
    #             （列内检测仍复用 ocr.small_columns.propose_in_column）
    dual_track_detector: str = _env("OCR_DUAL_TRACK_DETECTOR", "stage5")
    # 阶段八修正版的逐项开关（唯一读取点是 dual_track_fix/settings.py；
    # 跑批与正常入口都从这里取，避免两条路径各拼一套参数）。
    # 默认值 = stage8-v1 冻结配置：slots/clip/tighten/use_limits/relax_span 开，dedupe 关。
    dual_track_slots: bool = _env_bool("OCR_DUAL_TRACK_SLOTS", True)
    dual_track_clip: bool = _env_bool("OCR_DUAL_TRACK_CLIP", True)
    dual_track_tighten: bool = _env_bool("OCR_DUAL_TRACK_TIGHTEN", True)
    dual_track_use_limits: bool = _env_bool("OCR_DUAL_TRACK_USE_LIMITS", True)
    dual_track_relax_span: bool = _env_bool("OCR_DUAL_TRACK_RELAX_SPAN", True)
    # 同槽纵向重叠去重是负结果（命中 32→30、配对率跌破 0.90），默认必须关
    dual_track_dedupe_slot: bool = _env_bool("OCR_DUAL_TRACK_DEDUPE_SLOT", False)
    # 断组跨度上限比例：仅 relax_span 打开时生效（max(150, r×列高)）
    dual_track_span_ratio: float = _env_float("OCR_DUAL_TRACK_SPAN_RATIO", 0.9)
    # 轨框被列槽截断时，按最近空隙外延（而不是在槽边硬切）；贴底版框的组补到框内
    dual_track_gap_clip: bool = _env_bool("OCR_DUAL_TRACK_GAP_CLIP", False)
    dual_track_bound_bottom: bool = _env_bool("OCR_DUAL_TRACK_BOUND_BOTTOM", False)
    dual_track_band_slots: bool = _env_bool("OCR_DUAL_TRACK_BAND_SLOTS", False)
    # v4：从原图 + 现有列槽自动触发跨槽联合取样（默认开；消融时才关）
    dual_track_auto_joint: bool = _env_bool("OCR_DUAL_TRACK_AUTO_JOINT", True)
    # 单页最多复识多少个组（0=不限）；用于上传通道的时延兜底。
    dual_track_max_groups: int = _env_int("OCR_DUAL_TRACK_MAX_GROUPS", 0)
    # 复识裁图的放大倍数（与既有小字实验一致：native=1.0；2.0 用于低清页对照）
    dual_track_zoom: float = _env_float("OCR_DUAL_TRACK_ZOOM", 1.0)
    # 非空时把每条证据的裁图（旋转后）落盘到该目录；空=不留图（线上默认）
    dual_track_crop_dir: str = _env("OCR_DUAL_TRACK_CROP_DIR", "")
    # 两路候选的取舍策略（P2）：
    #   auto     —— 默认，按 ocr/score.py 的复合无监督分择优
    #   vertical —— 强制逐列（无逐列结果时回退整页），用于 A/B 对照
    #   page     —— 强制整页，用于 A/B 对照
    pick: str = _env("OCR_PICK", "auto")
    # 择优余量：逐列分需超过整页分 × margin 才采用。
    # 实测（v5 / 34 页 + 医家类 20 页）：margin=1.02 时逐列一页都选不上（等价整页，零劣化）；
    # margin=1.00 时改判 3 页，验证集中位不变、均值略降，但医家类有一页从 0.302 劣化到 0.449。
    # 结论：当前复合分不足以承担改判，默认保留 2% 余量，宁可不用也不劣化。
    pick_margin: float = _env_float("OCR_PICK_MARGIN", 1.02)
    # 阶段七 P0：版面方向判据（全部只用「检测框几何 / 图像墨迹」无监督特征，不读 GT / CER）
    #   old —— 与阶段六完全一致：竖长条框占比 ≥0.30 且投影列数 ≥3
    #   new —— 追加两条对 det 碎片鲁棒的信号：图像层规则竖列、密集页的投影列规则性
    dir_rule: str = _env("OCR_DIR_RULE", "new")
    dir_min_img_cols: int = _env_int("OCR_DIR_MIN_IMG_COLS", 5)
    dir_min_img_aspect: float = _env_float("OCR_DIR_MIN_IMG_ASPECT", 3.0)
    dir_min_boxes: int = _env_int("OCR_DIR_MIN_BOXES", 20)
    dir_min_cols: int = _env_int("OCR_DIR_MIN_COLS", 8)
    dir_max_gap_cv: float = _env_float("OCR_DIR_MAX_GAP_CV", 0.5)
    col_min_w: int = _env_int("OCR_COL_MIN_W", 12)
    col_gap_ratio: float = _env_float("OCR_COL_GAP_RATIO", 0.02)
    rotate: int = _env_int("OCR_ROTATE", 90)     # 90=逆时针（实测有效），270=顺时针
    # 识别模型路径：三级回退（见 _resolve_rec_model）——
    #   ① TCM_OCR_REC_MODEL 显式指定；② 自动探测 模型权重/PP-OCRv5_server_rec_official.onnx，
    #   不存在时探测 模型权重/ch_PP-OCRv5_rec_mobile.onnx；
    #   ③ 都没有则用包内简体 ch_PP-OCRv3_rec（CER 明显更差，会在 notes / health 里标注）。
    rec_model: str = _REC_MODEL_PATH
    rec_model_source: str = _REC_MODEL_SOURCE
    det_model: str = _DET_MODEL_PATH
    det_model_source: str = _DET_MODEL_SOURCE
    rotate_det: bool = _env_bool("OCR_ROTATE_DET", False)
    demo_fallback: bool = _env_bool("OCR_DEMO_FALLBACK", True)

    # ---- 抽取层开关（阶段九新增；阈值集中在这里，不散落在规则里）----
    # 剂量抽取是否要求药名命中词典：0=放宽（默认，真实古籍页才抽得到），1=回到阶段八行为
    extract_dose_strict: bool = _env_bool("EXTRACT_DOSE_STRICT", False)
    # 错字容忍：与词典项编辑距离 ≤1 的片段在低置信块上尝试匹配（默认开）
    extract_fuzzy: bool = _env_bool("EXTRACT_FUZZY", True)
    # 错字容忍触发的置信度上限：只对「OCR 自己都不确定」的块做模糊匹配，避免误报
    extract_fuzzy_max_conf: float = _env_float("EXTRACT_FUZZY_MAX_CONF", 0.90)


@dataclass(frozen=True)
class LlmConfig:
    """大模型配置。

    backend 可选：
      none   —— 默认。不加载模型、不联网，用规则 + 桩完成端到端演示。
      ollama —— 本机 Ollama 的 OpenAI 兼容接口（默认 http://127.0.0.1:11434/v1）。
      vllm   —— 本机 vLLM 的 OpenAI 兼容接口（自行设置 TCM_LLM_BASE_URL）。
    切换示例：set TCM_LLM_BACKEND=ollama && set TCM_LLM_MODEL=qwen2.5:7b
      cloud  —— HTTPS OpenAI 兼容服务，凭据从服务端环境变量读取。
    """

    # TCM_EXTRACT_BACKEND 支持 auto、rules、cloud、hybrid 和可选的 formula_card（方剂卡片两阶段统一抽取）。
    # auto 在启用大模型复核且后端可用时使用混合模式，否则保持原有选择。
    backend: str = _env("LLM_BACKEND", "none")
    base_url: str = _env("LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    model: str = _env("LLM_MODEL", "qwen2.5:7b")
    timeout: int = _env_int("LLM_TIMEOUT", 120)
    max_tokens: int = _env_int("LLM_MAX_TOKENS", 512)
    temperature: float = _env_float("LLM_TEMPERATURE", 0.1)
    response_format: str = _env("LLM_RESPONSE_FORMAT", "json_object")
    thinking: str = _env("LLM_THINKING", "")
    extract_backend: str = _env("EXTRACT_BACKEND", "auto")
    # auto uses hybrid review only when this switch and an LLM backend are enabled.
    review_enabled: bool = _env_bool("LLM_REVIEW", False)
    # 复核专用参数：默认关闭云端长思考、扩大输出上限、收紧单次超时，避免上传页耗时暴增或截断。
    review_thinking: str = _env("LLM_REVIEW_THINKING", "disabled")
    review_timeout: int = _env_int("LLM_REVIEW_TIMEOUT", 45)
    review_max_tokens: int = _env_int("LLM_REVIEW_MAX_TOKENS", 3072)

    @property
    def enabled(self) -> bool:
        if self.backend.lower() == "cloud":
            try:
                url = urlsplit(self.base_url)
                return bool(url.scheme == "https" and url.hostname and not url.username and not url.password and not url.query and not url.fragment and self.model.strip() and os.environ.get("TCM_LLM_API_KEY", "").strip())
            except ValueError:
                return False
        return self.backend.lower() in {"ollama", "vllm"} and self.is_local()

    def is_local(self) -> bool:
        """仅允许本机地址，杜绝任何云端在线推理。"""
        try:
            url = urlsplit(self.base_url)
            return url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost"} and not url.username and not url.password and not url.query and not url.fragment
        except ValueError:
            return False


@dataclass(frozen=True)
class VectorConfig:
    """本地向量索引配置。

    backend 可选：
      none —— 关闭向量通道，仅走稀疏检索。
      hash —— 内置哈希向量（标准库实现，零依赖，仅用于打通链路，非语义向量）。
      ollama —— **语义向量**：调用本机 Ollama 的 embedding 模型（默认 bge-m3），
                对应 qa/embed.py；索引持久化到 data/store/vectors/。
    """

    backend: str = _env("VECTOR_BACKEND", "none")
    dim: int = _env_int("VECTOR_DIM", 128)
    enabled: bool = _env_bool("VECTOR_ENABLED", False)


@dataclass(frozen=True)
class EmbedConfig:
    """语义向量（embedding）配置 —— 纯本地，禁止任何云端调用。

    backend 可选：
      local  —— 默认。本地 ONNX 模型（bge-small-zh-v1.5，512 维），
                用 onnxruntime + tokenizers 推理，见 qa/embed_local.py；
      ollama —— 走本机 Ollama 的 embedding 接口（需先 ollama pull 向量模型）；
      none   —— 关闭语义向量，问答退化为字面检索。
    """

    backend: str = _env("EMBED_BACKEND", "local")           # local | ollama | none
    model: str = _env("EMBED_MODEL", "bge-small-zh-v1.5")
    model_dir: str = _env("EMBED_MODEL_DIR", "模型权重/bge-small-zh-v1.5")
    base_url: str = _env("EMBED_BASE_URL", "")              # 仅 ollama 后端使用
    timeout: int = _env_int("EMBED_TIMEOUT", 120)
    batch_size: int = _env_int("EMBED_BATCH", 16)
    max_length: int = _env_int("EMBED_MAX_LENGTH", 512)
    threads: int = _env_int("EMBED_THREADS", 4)

    def resolved_base_url(self) -> str:
        return (self.base_url or LlmConfig().base_url or "").rstrip("/")

    @property
    def enabled(self) -> bool:
        mode = (self.backend or "").lower()
        if mode == "local":
            try:
                from pathlib import Path as _P
                root = _P(__file__).resolve().parents[1]
                base = _P(self.model_dir)
                base = base if base.is_absolute() else root / base
                return (base / "model.onnx").exists() and (base / "tokenizer.json").exists()
            except Exception:
                return False
        if mode == "ollama":
            url = self.resolved_base_url().lower()
            return url.startswith("http://127.0.0.1") or url.startswith("http://localhost")
        return False

    @property
    def is_local_onnx(self) -> bool:
        return (self.backend or "").lower() == "local"


@dataclass(frozen=True)
class RagConfig:
    """RAG（检索增强生成）参数。

    min_score 是**余弦相似度**的绝对阈值（0~1），与旧稀疏检索的分数尺度无关。
    answer_without_evidence 默认关闭（False）：当前已识别知识库未检索到直接依据时
    必须明确拒答，禁止模型用预训练医学知识冒充古籍依据；外部补充由独立 Web RAG 通道承担。
    """

    enabled: bool = _env_bool("RAG_ENABLED", True)
    top_k: int = _env_int("RAG_TOP_K", 6)
    # 0.49 是在 12 条域内 + 8 条域外问题上的实测拐点（域内召回 100%，误命中 12%），
    # 再叠加"字面锚点"校验把纯语义误命中压掉
    min_score: float = _env_float("RAG_MIN_SCORE", 0.49)
    relative_keep: float = _env_float("RAG_RELATIVE_KEEP", 0.72)
    answer_without_evidence: bool = _env_bool("RAG_ANSWER_WITHOUT_EVIDENCE", False)
    max_context_chars: int = _env_int("RAG_MAX_CONTEXT_CHARS", 3600)
    passage_chars: int = _env_int("RAG_PASSAGE_CHARS", 160)
    max_citations: int = _env_int("RAG_MAX_CITATIONS", 4)
    # 是否启用「多轮历史」上下文（前端可传 history）
    max_history: int = _env_int("RAG_MAX_HISTORY", 6)


@dataclass(frozen=True)
class WebSearchConfig:
    """外部权威古籍检索补充（Web RAG）配置。

    默认启用且零 Key 开箱可用（优先检索中文维基文库古籍正文 API）；
    如配置 TCM_TAVILY_API_KEY / TCM_BOCHA_API_KEY / TCM_WEB_SEARCH_API_KEY，
    则可自动叠加权威古籍域名白名单联网检索。
    """

    enabled: bool = _env_bool("WEB_SEARCH_ENABLED", True)
    provider: str = _env("WEB_SEARCH_PROVIDER", "auto")   # auto | wikisource | tavily | bocha | none
    timeout: int = _env_int("WEB_SEARCH_TIMEOUT", 10)
    cache_ttl_hours: int = _env_int("WEB_SEARCH_CACHE_TTL_HOURS", 168)
    max_sources: int = _env_int("WEB_SEARCH_MAX_SOURCES", 4)


@dataclass(frozen=True)
class QaConfig:
    """问答检索与拒答阈值。阈值是口径占位，未实测前不得当作评测结论。"""

    sparse_weight: float = _env_float("QA_SPARSE_WEIGHT", 1.0)
    vector_weight: float = _env_float("QA_VECTOR_WEIGHT", 0.0)
    top_k: int = _env_int("QA_TOP_K", 5)
    min_score: float = _env_float("QA_MIN_SCORE", 18.0)
    # 相对阈值：只保留 >= 最高分 × relative_keep 的证据，减少低相关噪声
    relative_keep: float = _env_float("QA_RELATIVE_KEEP", 0.6)
    min_evidence: int = _env_int("QA_MIN_EVIDENCE", 1)
    refuse_on_no_evidence: bool = _env_bool("QA_REFUSE_ON_NO_EVIDENCE", True)
    max_evidence: int = _env_int("QA_MAX_EVIDENCE", 3)


@dataclass(frozen=True)
class ServerConfig:
    host: str = _env("HOST", "127.0.0.1")
    port: int = _env_int("PORT", 8000)
    reload: bool = _env_bool("RELOAD", False)
    max_upload_mb: int = _env_int("MAX_UPLOAD_MB", 20)
    max_archive_upload_mb: int = _env_int("MAX_ARCHIVE_UPLOAD_MB", 200)
    max_import_pages: int = _env_int("MAX_IMPORT_PAGES", 200)
    import_pdf_dpi: int = _env_int("IMPORT_PDF_DPI", 200)


@dataclass(frozen=True)
class Config:
    paths: PathConfig = PathConfig()
    ocr: OcrConfig = OcrConfig()
    llm: LlmConfig = LlmConfig()
    vector: VectorConfig = VectorConfig()
    embed: EmbedConfig = EmbedConfig()
    rag: RagConfig = RagConfig()
    web_search: WebSearchConfig = WebSearchConfig()
    qa: QaConfig = QaConfig()
    server: ServerConfig = ServerConfig()
    demo_mode: bool = _env_bool("DEMO_MODE", True)
    disclaimer: str = "仅供参考、非诊疗建议"
    # 示例数据标注：只描述数据性质；OCR 默认真跑，标签由 app/main.py 按实际状态生成
    demo_badge: str = "示例数据 · 非命题单位样本"

    def summary(self) -> dict:
        """给 /api/health 与界面用的配置快照（不含任何密钥）。"""
        from pathlib import Path as _Path
        from ocr.routing import configured_engine, H1_ENGINE, H1_MODEL, H1_DETECTOR
        route = configured_engine()
        h1 = route == H1_ENGINE
        rec = (self.ocr.rec_model or "").strip()
        det = (self.ocr.det_model or "").strip()
        deim = (self.ocr.deim_det_model or "").strip()
        rec_name = _Path(rec).name if rec else BUNDLED_REC_MODEL
        return {
            "ocr_layout_engine": route,
            "ocr_backend": H1_ENGINE if h1 else self.ocr.backend,
            "ocr_det_backend": "deim_v2" if h1 else self.ocr.det_backend,
            "ocr_deim_det_model": H1_DETECTOR if h1 else (_Path(deim).name if deim else ""),
            "ocr_deim_det_model_source": "local" if h1 else self.ocr.deim_det_model_source,
            "ocr_auto_fallback": False if h1 else self.ocr.auto_fallback,
            "ocr_rec_model": H1_MODEL if h1 else rec_name,
            "ocr_rec_model_source": "local" if h1 else self.ocr.rec_model_source,
            "ocr_det_model": H1_DETECTOR if h1 else (_Path(det).name if det else BUNDLED_DET_MODEL),
            "ocr_det_model_source": "local" if h1 else self.ocr.det_model_source,
            "ocr_rotate_det": self.ocr.rotate_det,
            "ocr_col_seg_jiazhu": self.ocr.col_seg_jiazhu,
            "ocr_mixed_columns": self.ocr.mixed_columns,
            "ocr_mixed_columns_max_calls": self.ocr.mixed_columns_max_calls,
            "ocr_mixed_columns_max_seconds": self.ocr.mixed_columns_max_seconds,
            "ocr_deshowthrough": self.ocr.deshowthrough,
            "ocr_col_seg_jiazhu_scale": self.ocr.col_seg_jiazhu_scale,
            "ocr_col_seg_jiazhu_thin": self.ocr.col_seg_jiazhu_thin,
            "ocr_deim_jiazhu_pair": self.ocr.deim_jiazhu_pair,
            "ocr_small_columns_enabled": self.ocr.small_columns_enabled,
            "ocr_small_columns_server_enabled": self.ocr.small_columns_server_enabled,
            "extract_dose_strict": self.ocr.extract_dose_strict,
            "extract_fuzzy": self.ocr.extract_fuzzy,
            "extract_backend": self.llm.extract_backend,
            "llm_review_enabled": self.llm.review_enabled,
            "llm_backend": self.llm.backend,
            "llm_enabled": self.llm.enabled,
            "llm_base_url": self.llm.base_url if self.llm.enabled and self.llm.is_local() else "",
            "vector_backend": self.vector.backend,
            "embed_backend": self.embed.backend,
            "embed_model": self.embed.model,
            "embed_enabled": self.embed.enabled,
            "rag_enabled": self.rag.enabled,
            "rag_min_score": self.rag.min_score,
            "rag_top_k": self.rag.top_k,
            "rag_answer_without_evidence": self.rag.answer_without_evidence,
            "web_search_enabled": self.web_search.enabled,
            "web_search_provider": self.web_search.provider,
            "demo_mode": self.demo_mode,
            "disclaimer": self.disclaimer,
            "demo_badge": self.demo_badge,
            "server": f"{self.server.host}:{self.server.port}",
            "root": str(self.paths.root),
        }

    def to_dict(self) -> dict:
        def _plain(value):
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {k: _plain(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_plain(v) for v in value]
            return value

        return _plain(asdict(self))


# 全局单例：其他模块只读它，不各自解析环境变量
CONFIG = Config()

# Keep PathConfig() as the canonical production path for the reviewer guard.
if _env("WORKBENCH_DATA", ""):
    from dataclasses import fields, replace
    _data = Path(os.environ["TCM_WORKBENCH_DATA"]).resolve()
    _paths = CONFIG.paths
    _overrides = {f.name: _data / path.relative_to(_paths.data_dir)
                  for f in fields(_paths) if (path := getattr(_paths, f.name)).is_relative_to(_paths.data_dir)}
    if (_data.is_relative_to(_paths.data_dir.resolve()) or
            any(not path.resolve().is_relative_to(_data) for path in _overrides.values())):
        raise ValueError("独立工作台数据目录不能指向正式库或外部链接。")
    CONFIG = replace(CONFIG, paths=replace(_paths, **_overrides))
