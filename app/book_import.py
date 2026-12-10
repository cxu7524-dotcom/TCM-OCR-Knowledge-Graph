"""整书 PDF 与扫描图片压缩包的安全检查、渲染和清理工具。"""
from __future__ import annotations

import importlib
import importlib.metadata
import io
import logging
import re
import shutil
import time
import zipfile
from pathlib import Path

from PIL import Image

from app.config import CONFIG

ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
_LOG = logging.getLogger(__name__)
_PDF_UNAVAILABLE = "当前环境未安装 PDF 渲染库（推荐安装 pypdfium2），暂不支持 PDF 导入；ZIP 压缩包导入可正常使用。"


class PdfBackendUnavailableError(RuntimeError):
    """当前环境没有可用的 PDF 渲染库。"""


def _backend():
    for name in ("pypdfium2", "fitz"):
        try:
            module = importlib.import_module(name)
            if name == "fitz" and not hasattr(module, "open"):
                continue
            return name, module
        except (ImportError, OSError):
            continue
    return None, None


def pdf_backend_status() -> dict:
    """探测可用的 PDF 渲染库及其安装版本。"""
    name, module = _backend()
    if name is None:
        return {"ready": False, "backend": None, "note": _PDF_UNAVAILABLE}
    try:
        version = importlib.metadata.version("PyMuPDF" if name == "fitz" else name)
    except Exception:
        version = getattr(module, "__version__", "未知版本")
    return {"ready": True, "backend": name, "note": f"PDF 渲染库 {name} 可用，版本：{version}"}


def natural_sort_key(text: str) -> tuple:
    """按数字大小和不区分大小写的文本生成自然排序键。"""
    return tuple((0, int(part)) if part.isascii() and part.isdigit() else (1, part.lower())
                 for part in re.split(r"([0-9]+)", text) if part)


def parse_page_range(spec: str | None, total_pages: int, *, max_pages: int) -> list[int]:
    """解析页码和闭区间，返回去重升序的页码。"""
    if total_pages <= 0 or max_pages <= 0:
        raise ValueError("总页数和导入页数上限必须大于零")
    if spec is None or not spec.strip():
        if total_pages > max_pages:
            raise ValueError(f"总页数超过导入上限 {max_pages}，请按范围分段导入，例如 1-{max_pages}")
        return list(range(1, total_pages + 1))
    selected = set()
    for part in re.split(r"[,，]", spec):
        match = re.fullmatch(r"\s*([0-9]+)\s*(?:-\s*([0-9]+)\s*)?", part)
        if not match:
            raise ValueError("页码范围格式无效，请使用英文或中文逗号分隔页码和区间")
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) is not None else start
        if start <= 0 or end <= 0 or start > total_pages or end > total_pages:
            raise ValueError(f"页码必须在 1 到 {total_pages} 之间")
        if start > end:
            raise ValueError("页码区间的起始页不能大于结束页")
        if end - start + 1 > max_pages:
            raise ValueError(f"选中页数超过导入上限 {max_pages}")
        selected.update(range(start, end + 1))
        if len(selected) > max_pages:
            raise ValueError(f"选中页数超过导入上限 {max_pages}")
    return sorted(selected)


def _pdf_error(exc: Exception) -> ValueError:
    message = str(exc).lower()
    if any(word in message for word in ("password", "encrypted", "encrypt", "密码", "加密")):
        return ValueError("不支持加密或受密码保护的 PDF 文件，请先解密后重新上传")
    return ValueError("PDF 文件已损坏或无法解析")


def _open_pdf(path: Path, name: str, module):
    try:
        return module.PdfDocument(str(path)) if name == "pypdfium2" else module.open(str(path))
    except Exception as exc:
        raise _pdf_error(exc) from exc


def _check_pdf(pdf, name: str) -> int:
    if name == "pypdfium2":
        import pypdfium2.raw as pdfium_raw
        if pdfium_raw.FPDF_GetSecurityHandlerRevision(pdf.raw) >= 0:
            raise ValueError("不支持加密或受密码保护的 PDF 文件，请先解密后重新上传")
    if name == "fitz" and (pdf.needs_pass or pdf.is_encrypted):
        raise ValueError("不支持加密或受密码保护的 PDF 文件，请先解密后重新上传")
    total = len(pdf)
    if total <= 0:
        raise ValueError("PDF 文件没有可导入的页面")
    return total


def inspect_pdf(path: Path) -> dict:
    """仅读取 PDF 页数，不渲染页面，并及时关闭文档。"""
    name, module = _backend()
    if name is None:
        raise PdfBackendUnavailableError(_PDF_UNAVAILABLE)
    pdf = _open_pdf(path, name, module)
    try:
        try:
            total = _check_pdf(pdf, name)
        except ValueError:
            raise
        except Exception as exc:
            raise _pdf_error(exc) from exc
    finally:
        pdf.close()
    return {"source_kind": "pdf", "total_source_pages": total, "skipped_count": 0,
            "skipped_samples": [], "items": [
                {"source_page_no": i, "source_label": f"第 {i} 页", "member_name": ""}
                for i in range(1, total + 1)]}


def _decoded_name(info: zipfile.ZipInfo) -> str:
    if info.flag_bits & 0x800:
        return info.filename
    try:
        raw = info.filename.encode("cp437", errors="strict")
    except UnicodeError:
        return info.filename
    for encoding in ("utf-8", "gb18030", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeError:
            pass
    return info.filename


def _safe_name(name: str) -> None:
    if ("\x00" in name or name.startswith(("/", "\\")) or
            re.search(r"[A-Za-z]:", name) or ".." in name.replace("\\", "/").split("/")):
        raise ValueError("ZIP 压缩包包含不安全的文件路径")


def _check_member(info: zipfile.ZipInfo) -> str:
    if info.flag_bits & 1:
        raise ValueError("不支持加密 ZIP 压缩包，请解密后重新上传")
    if ((info.external_attr >> 16) & 0o170000) == 0o120000:
        raise ValueError("ZIP 压缩包包含不支持的符号链接")
    _safe_name(info.orig_filename)
    _safe_name(info.filename)
    display = _decoded_name(info)
    _safe_name(display)
    return display


def inspect_zip(path: Path, *, max_single_bytes: int, max_total_bytes: int) -> dict:
    """检查压缩包成员和声明大小，按自然顺序列出候选图片。"""
    candidates = []
    skipped = []
    skipped_count = 0
    total_size = 0
    try:
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                display = _check_member(info)
                if info.is_dir():
                    continue
                parts = display.replace("\\", "/").split("/")
                if (any(p == "__MACOSX" or p.startswith(".") for p in parts) or
                        Path(parts[-1]).suffix.lower() not in ALLOWED_IMAGE_SUFFIXES):
                    skipped_count += 1
                    if len(skipped) < 20:
                        skipped.append(display)
                    continue
                if info.file_size > max_single_bytes:
                    raise ValueError(f"ZIP 中的图片超过单文件大小上限：{display}")
                total_size += info.file_size
                if total_size > max_total_bytes:
                    raise ValueError("ZIP 中的图片总大小超过上限")
                candidates.append((display, info))
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise ValueError("ZIP 压缩包已损坏或无法打开") from exc
    if not candidates:
        raise ValueError("ZIP 压缩包中没有可导入的图片")
    candidates.sort(key=lambda item: natural_sort_key(item[0]))
    items = [{"source_page_no": i, "source_label": display, "member_name": info.filename,
              "file_size": info.file_size} for i, (display, info) in enumerate(candidates, 1)]
    return {"source_kind": "zip", "total_source_pages": len(items), "skipped_count": skipped_count,
            "skipped_samples": skipped, "items": items}


def _rgb(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        rgba.close()
        return background
    return image.convert("RGB")


def _encode_image(image: Image.Image, max_bytes: int | None) -> tuple[bytes, str]:
    out = io.BytesIO()
    image.save(out, format="PNG")
    raw = out.getvalue()
    if max_bytes is None or len(raw) <= int(max_bytes * 0.9):
        return raw, ".png"
    limit = int(max_bytes * 0.9)
    current = image.copy()
    try:
        while True:
            for quality in (92, 88, 82):
                out = io.BytesIO()
                current.save(out, format="JPEG", quality=quality, optimize=True)
                raw = out.getvalue()
                if len(raw) <= limit:
                    return raw, ".jpg"
            width, height = current.size
            if width == 1 and height == 1:
                raise ValueError("页面图片无法压缩到允许的大小")
            resized = current.resize((max(1, int(width * 0.85)), max(1, int(height * 0.85))), Image.Resampling.LANCZOS)
            current.close()
            current = resized
    finally:
        current.close()


def render_pdf_page(pdf_path: Path, page_index_1based: int, *, dpi: int = 200,
                    max_side_px: int = 4200, max_bytes: int | None = None) -> tuple[bytes, str]:
    """按像素及字节上限渲染单页，并验证生成的图片。"""
    if page_index_1based < 1 or dpi <= 0 or max_side_px <= 0 or (max_bytes is not None and max_bytes <= 0):
        raise ValueError("页码、分辨率和大小上限必须大于零")
    name, module = _backend()
    if name is None:
        raise PdfBackendUnavailableError(_PDF_UNAVAILABLE)
    pdf = _open_pdf(pdf_path, name, module)
    try:
        total = _check_pdf(pdf, name)
        if page_index_1based > total:
            raise ValueError("页码超出 PDF 总页数")
        page = pdf[page_index_1based - 1]
        try:
            if name == "pypdfium2":
                width, height = page.get_size()
            else:
                width, height = page.rect.width, page.rect.height
            if width <= 0 or height <= 0:
                raise ValueError("PDF 页面尺寸无效")
            scale = min(dpi / 72.0, max_side_px / max(width, height))
            if name == "pypdfium2":
                bitmap = page.render(scale=scale)
                try:
                    pil = bitmap.to_pil()
                    try:
                        image = _rgb(pil)
                    finally:
                        pil.close()
                finally:
                    bitmap.close()
            else:
                pix = page.get_pixmap(matrix=module.Matrix(scale, scale), alpha=True)
                pil = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
                try:
                    image = _rgb(pil)
                finally:
                    pil.close()
            try:
                raw, suffix = _encode_image(image, max_bytes)
            finally:
                image.close()
        finally:
            if name == "pypdfium2":
                page.close()
    finally:
        pdf.close()
    with Image.open(io.BytesIO(raw)) as verified:
        verified.verify()
    return raw, suffix


def extract_zip_image(zip_path: Path, member_name: str, *, max_single_bytes: int) -> tuple[bytes, str]:
    """分块读取并验证 ZIP 图片，限制实际解压大小。"""
    _safe_name(member_name)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            info = zf.getinfo(member_name)
            display = _check_member(info)
            if info.file_size > max_single_bytes:
                raise ValueError("ZIP 图片超过单文件大小上限")
            buf = bytearray()
            with zf.open(info, "r") as fp:
                while True:
                    chunk = fp.read(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if len(buf) > max_single_bytes:
                        raise ValueError("ZIP 图片解压后超过单文件大小上限")
        with Image.open(io.BytesIO(buf)) as image:
            fmt = image.format
            image.verify()
        suffix = Path(display.replace("\\", "/")).suffix.lower()
        if suffix not in ALLOWED_IMAGE_SUFFIXES:
            suffix = {"PNG": ".png", "JPEG": ".jpg", "BMP": ".bmp", "WEBP": ".webp", "TIFF": ".tif"}.get(fmt)
            if suffix is None:
                raise ValueError("ZIP 文件中的图片格式不受支持")
        return bytes(buf), suffix
    except (zipfile.BadZipFile, OSError, EOFError, KeyError) as exc:
        raise ValueError("ZIP 图片已损坏、无法读取或不存在") from exc


def cleanup_dir(path: Path, *, allowed_root: Path | None = None) -> bool:
    """仅删除允许目录内部的子目录，失败时记录警告。"""
    try:
        root = Path(allowed_root if allowed_root is not None else getattr(
            CONFIG.paths, "imports_dir", CONFIG.paths.store_dir / "imports")).resolve()
        target = Path(path).resolve()
        if root not in target.parents:
            _LOG.warning("拒绝删除导入目录之外的路径：%s", path)
            return False
        if not target.exists():
            return False
        for attempt in range(5):
            try:
                shutil.rmtree(target)
                return True
            except (PermissionError, OSError) as exc:
                if attempt == 4:
                    _LOG.warning("清理导入目录失败：%s，原因：%s", path, exc)
                    return False
                time.sleep(0.05 * (attempt + 1))
    except (OSError, RuntimeError, ValueError) as exc:
        _LOG.warning("检查导入目录失败：%s，原因：%s", path, exc)
        return False
    return False
