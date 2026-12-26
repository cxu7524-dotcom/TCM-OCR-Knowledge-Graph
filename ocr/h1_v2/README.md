# H1-v2 工作台识别

工作台下次启动后，新的真实图片、PDF 和 ZIP 内的新页、显式单页重跑默认使用 H1-v2。启动脚本为主仓的 `启动操作台.bat`。服务启动和查看历史页面都不会主动重识别。导入重试若已有成功回执会复用已保存页。

## 核对使用的路径

- 在 `GET /api/health` 查看 `modules.ocr.layout_engine`、`rec_model_name` 和 `configuration_error`。文件检查通过不能证明显卡可用。
- 在 `GET /api/pages/{page_id}/ocr` 查看该页实际的 `engine` 和 `rec_model`。新路径分别为 `h1_v2` 和 `TongGuOCR Stage 3 (H1-v2)`。历史页保留原有引擎记录。
- 在启动进程的环境中设置 `TCM_OCR_LAYOUT_ENGINE=legacy` 可切回旧流程，`v2` 选用旧 V2 与 RapidOCR，`h1_v2` 显式启用 H1-v2。未指定整页路径时，显式的 `TCM_OCR_BACKEND=rapidocr` 仍选择旧流程。演示模式独立。更改后重新启动工作台。

## 取用正文

`blocks` 按右半叶到左半叶保存采信正文。每块的 `text` 是当前正文，`text_original` 是 OCR 原文。模型的换行可能把“黄芩”“六”“分”分开。块坐标对应半叶区域，不能据此推断单字位置。模型没有返回字符置信度，兼容字段 `conf` 保留默认值。

`page.layout.detail` 是本次 OCR 的原始快照。人工校勘后以当前 `blocks` 为准。直接使用原始 OCR 时，逐段读取 `body_segments`，结合 `reading_order` 和 `body_barriers` 判断断点。遇正文待审时中断连续阅读，包括前后页之间的连接。`main_text` 仅供正文展示。

| 字段 | 内容 |
| --- | --- |
| `body_pending` | 待核正文和无可靠版框的整半叶识别串 |
| `top_margin_verified`、`top_margin_pending` | 前者为独立采信的眉批，后者为历史兼容字段，新结果留空 |
| `review_queue`、`blank_regions` | 待审、跳过区域的编号 |
| `raw_regions` | 原始串、解码串、门控依据、停止原因、原图四边形、半叶变换和裁片信息 |

## 高清页和眉批

H1-v2 从原图解码一次。工作图只用于 Stage 8、方向直线估计和墨迹证据。高清版框和 DEIM 检测沿用原图，双行分组框按两个轴的实际比例回投，再通过半叶仿射变换定位。裁片仍取自高清原图或高清纠偏结果。当前链路未使用透视或非线性变换。

- `TCM_H1_WORK_MAX_EDGE` 默认 2048，较小页不放大。设为 0 可以诊断全尺寸版面分析，其他正值需至少为 1024。
- `TCM_H1_PARALLEL_FRAMES=0` 可停用高清版框与工作图 Stage 8 的并行处理。默认在需要缩图时开启。
- `margin_ink.MarginThresholds` 集中定义天头视觉检测阈值。只有 verified 天头进入队列，非文字、低证据、未完整解码的眉批不会进入普通待核列表。正文 pending 和 full_fallback 照常送模并保留断点。历史快照保持原样。
- `scripts/h1_benchmark.py` 可从本地原图通过上传函数运行独立数据库评测。用新的结果名执行，避免覆盖既有结果。评测参数与样本见 `output/h1_perf`。

## 运行环境

主进程用项目环境执行 DEIM 和版面处理。独立进程只在有识别任务时加载本地 TongGuOCR Stage 3，要求支持 BF16 的 CUDA 显卡。进程按顺序处理图片，空闲 180 秒后退出。失败时明确报错，重跑无采信正文时保留原页。

- `TCM_H1_ROOT` 默认为主仓同级的 `output/LayoutV2_Stage55_20261214/08a_ancient_ocr_benchmark`。使用其 `environments/torch`、`models/tongguocr` 和 `third_party/g1/tongguocr/ocr`，不依赖历史预测或评分文件。
- `TCM_H1_PACKAGES` 可指定独立依赖目录。未设置时优先用主仓 `.h1-v2/packages`，不存在时使用上述根目录下的 `environments/tongguocr`。本机离线恢复的依赖和 wheel 校验清单保存在 `.h1-v2`，由 Git 忽略，迁移到别的机器时需要单独准备。
- 在主仓运行 `& .\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_h1_v2.py` 可执行无推理测试，使用模拟识别结果和临时数据库。
