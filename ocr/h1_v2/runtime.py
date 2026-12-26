"""One lazily started, serialized TongGuOCR process per workbench. No model imports here."""

from __future__ import annotations

import atexit
import base64
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Lock, Thread, Timer

from ..routing import H1_DETECTOR

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT.parent / "output/LayoutV2_Stage55_20261214/08a_ancient_ocr_benchmark"
DEIM_SHA = "f9a41c8453dd687f370bee199fd6d47ecf583cc14f1d839a0b416db39b356e8c"


class H1Error(RuntimeError):
    """Recognition failed. Do not commit an empty page or substitute another engine."""


def assets():
    return Path(os.getenv("TCM_H1_ROOT") or DEFAULT_ROOT).expanduser().resolve()


def interpreter(root):
    return root / (
        "environments/torch/Scripts/python.exe"
        if os.name == "nt"
        else "environments/torch/bin/python"
    )


def packages(root):
    override = os.getenv("TCM_H1_PACKAGES")
    if override:
        return Path(override).expanduser().resolve()
    local = PROJECT / ".h1-v2/packages"
    return local if local.is_dir() else root / "environments/tongguocr"


def check_files():
    """Static checks only. No Torch import, detector session or GPU access."""
    root = assets()
    deps = packages(root)
    required = [
        PROJECT / "模型权重" / H1_DETECTOR,
        interpreter(root),
        deps / "transformers/__init__.py",
        deps / "tokenizers/__init__.py",
        root / "third_party/g1/tongguocr/ocr/preprocess.py",
        root / "third_party/g1/tongguocr/ocr/relation_tokens.py",
    ]
    required.extend(
        root / "models/tongguocr" / f
        for f in (
            "model.safetensors",
            "config.json",
            "generation_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "tokenizer_config.json",
            "tokenizer.json",
        )
    )
    for path in required:
        try:
            exists = path.is_file()
        except OSError as exc:
            raise H1Error(
                f"H1-v2 无法读取 {path.parent.name}/{path.name}，请检查目录权限或 TCM_H1_PACKAGES。"
            ) from exc
        if not exists:
            raise H1Error(
                f"H1-v2 缺少 {path.parent.name}/{path.name}，请检查 TCM_H1_ROOT 和 TCM_H1_PACKAGES。"
            )
    return root


def _drain(stream, replies):
    try:
        for line in stream:
            replies.put(line)
    finally:
        replies.put(None)


class LocalWorker:
    def __init__(self):
        self.lock = Lock()
        self.proc = self.timer = self.root = None

    def _start(self, root):
        env = os.environ.copy()
        env.update(
            HF_HOME=str(PROJECT / ".h1-v2/hf"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="1",
        )
        self.proc = subprocess.Popen(
            [
                str(interpreter(root)),
                "-I",
                "-B",
                "-X",
                "utf8",
                "-u",
                str(Path(__file__).with_name("worker.py")),
                str(root),
                str(packages(root)),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=env,
            cwd=PROJECT,
        )
        self.root = root
        self.replies = Queue()
        Thread(target=_drain, args=(self.proc.stdout, self.replies), daemon=True).start()

    def _stop(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        finally:
            proc.stdin.close()
            proc.stdout.close()

    def close(self):
        with self.lock:
            self._stop()

    def _expire(self, timer):
        with self.lock:
            if self.timer is timer:
                self._stop()

    def recognize(self, pictures):
        if not pictures:
            return {}
        with self.lock:
            if self.timer:
                self.timer.cancel()
                self.timer = None
            try:
                root = check_files()
                if not self.proc or self.proc.poll() is not None or root != self.root:
                    self._stop()
                    self._start(root)
                results = {}
                for index, jpeg in pictures.items():
                    self.proc.stdin.write(base64.b64encode(jpeg).decode("ascii") + "\n")
                    self.proc.stdin.flush()
                    # First request can include weight verification and a cold GPU start.
                    line = self.replies.get(timeout=360 if not results else 210)
                    if not line:
                        raise H1Error("H1-v2 识别进程退出，请检查本地 CUDA 和显存。")
                    result = json.loads(line)
                    if result.get("error"):
                        raise H1Error("H1-v2 识别失败，" + result["error"])
                    results[index] = result
                timer = self.timer = Timer(180, lambda: self._expire(timer))
                timer.daemon = True
                timer.start()
                return results
            except Exception as exc:
                self._stop()
                if isinstance(exc, H1Error):
                    raise
                reason = "等待超时" if isinstance(exc, Empty) else type(exc).__name__
                raise H1Error(f"H1-v2 本地识别进程异常（{reason}），请检查运行环境。") from exc


worker = LocalWorker()
atexit.register(worker.close)
