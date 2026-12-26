"""Isolated Stage 3 process. One JPEG per line. Only JSON replies go to stdout."""

import base64
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
import traceback

REPEAT = re.compile(r"(.)\1{63,}|(.{2,32}?)\2{15,}", re.S)
MAX_TOKENS = 8192
WEIGHTS = {
    "config.json": "54daa949d855602da0aff992a566bc71c15a9bf890b2ce3bf617f70cdd9e95ee",
    "generation_config.json": "c508f7cd4fd470213212f0e2408e023984f9ddff23b118bbd79f0056bac6b6d3",
    "model.safetensors": "5c7ddcebdd801c4c8db022b9791a85ef69f1db2e0ed673fce3d5e7f5f71ee3e5",
    "processor_config.json": "f1a065a3eaba45a8b9a9ec1eecbfaba5e60993484edd15818c63c74c1cdbde00",
    "chat_template.jinja": "062e7ee4cc8defa88a5938b5d456dc60366ffd80647f918946ee747bf09ddc7c",
    "tokenizer_config.json": "1b38c3d4d8b627fecb2820893eca17d9a1b59d1a1afbb52abbbbb507d18de11d",
    "tokenizer.json": "1b650d9e39f2a6a3fc97aec9f2be5f2e9b0571b38f4adf573f6d43e95ba981f6",
}


def stop_reason(text, elapsed, count):
    if REPEAT.search("".join(text.split())):
        return "repeat"
    if count >= MAX_TOKENS:
        return "length"
    if elapsed >= 180:
        return "timeout"
    return None


def _verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise RuntimeError(f"文件与 8E 版本不符（{path.name}）")


def prepare_io(root, packages):
    """CPU-only image and text processing. Can be checked without loading weights."""
    official = root / "third_party/g1/tongguocr/ocr"
    _verify(
        official / "preprocess.py",
        "8dd20bd281d3abfd3f84bfd299eb7aad78c5cdaa6e377d288638ea7ab13d41cc",
    )
    _verify(
        official / "relation_tokens.py",
        "3ba8d19b85e69c5fb6cdb7f8ec96fbb8546b2d60fdd0e5873f5118f22bd83caa",
    )
    sys.path.insert(0, str(packages))
    import torch
    from transformers import AutoProcessor

    sys.path.insert(0, str(official))
    from preprocess import prepare_pil_image
    from relation_tokens import strip_control_tokens, relation_tokens_to_newlines

    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(
        (root / "models/tongguocr").as_posix(), local_files_only=True, trust_remote_code=False
    )
    processor.image_max_pixels = 1048576
    processor.image_min_pixels = 1024
    processor.image_do_pan_and_scan = processor.crop_to_patches = False
    prompt = [
        dict(role="user", content=[dict(type="image"), dict(type="text", text="Text Recognition:")])
    ]
    template = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    special = processor.tokenizer.all_special_tokens

    def prepare(jpeg):
        image = prepare_pil_image(io.BytesIO(jpeg), image_max_pixels=1048576, image_min_pixels=1024)
        return processor(text=template, images=[image], return_tensors="pt")

    def decode(ids):
        raw = processor.decode(ids, skip_special_tokens=False)
        return raw, relation_tokens_to_newlines(strip_control_tokens(raw, special))

    return prepare, decode


def _load_model(root, packages):
    model_dir = root / "models/tongguocr"
    for filename, digest in WEIGHTS.items():
        _verify(model_dir / filename, digest)
    prepare, decode = prepare_io(root, packages)
    import torch
    from transformers import AutoModelForImageTextToText

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要支持 BF16 的 CUDA 显卡")
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    return model, prepare, decode, eos


def load(root, packages):
    model, prepare, decode, eos = _load_model(root, packages)
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Safety(StoppingCriteria):
        def __init__(self, start, skip):
            self.start, self.skip, self.stop = start, skip, None

        def __call__(self, input_ids, scores, **kwargs):
            # 每步仍检查时限和长度。每 8 个 token 才同步回 CPU 做整串重复检查，
            # 结束时再查尾段。异常重复最多多生成 7 步，绝不采信含重复的正文。
            count = input_ids.shape[1] - self.skip
            elapsed = time.monotonic() - self.start
            if count % 8 == 0:
                ids = input_ids[0, self.skip :].tolist()
                self.stop = stop_reason(decode(ids)[1], elapsed, count)
            elif count >= MAX_TOKENS or elapsed >= 180:
                self.stop = stop_reason("", elapsed, count)
            return torch.full(
                (input_ids.shape[0],), bool(self.stop), device=input_ids.device, dtype=torch.bool
            )

    def recognize(jpeg):
        start = time.monotonic()
        batch = prepare(jpeg)
        inputs = {k: v.to("cuda:0") for k, v in batch.items()}
        guard = Safety(start, inputs["input_ids"].shape[1])
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_TOKENS,
                do_sample=False,
                stopping_criteria=StoppingCriteriaList([guard]),
            )
        ids = out[0, guard.skip :].tolist()
        raw, text = decode(ids) if ids else ("", "")
        repeat = bool(REPEAT.search("".join(text.split())))
        stop = guard.stop or ("repeat" if repeat else "eos" if ids and ids[-1] in eos else "other")
        return dict(
            sha=hashlib.sha256(jpeg).hexdigest(),
            raw=raw,
            text=text,
            tokens=len(ids),
            status="ok" if stop == "eos" else "partial",
            stop=stop,
            empty=not text.strip(),
            cap=len(ids) >= MAX_TOKENS,
            repeat=repeat,
        )

    return recognize


def serve(requests, replies, root, packages):
    try:
        recognize = None
        for line in requests:
            # Drain the pipe before the cold load so the caller's timeout covers it.
            if recognize is None:
                recognize = load(root, packages)
            result = recognize(base64.b64decode(line.strip(), validate=True))
            print(json.dumps(result, ensure_ascii=False), file=replies, flush=True)
    except Exception as exc:
        traceback.print_exc()
        reason = str(exc)[:120] if type(exc) is RuntimeError else type(exc).__name__
        print(json.dumps({"error": reason}), file=replies, flush=True)


if __name__ == "__main__":
    replies, sys.stdout = sys.stdout, sys.stderr
    serve(sys.stdin, replies, Path(sys.argv[1]), Path(sys.argv[2]))
