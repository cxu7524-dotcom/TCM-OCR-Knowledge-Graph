"""Optional read-only location evidence for an existing OCR snapshot."""
import logging

logger = logging.getLogger(__name__)


def column_payload(page, blocks, version, resolve_image, *, reviews=None):
    if page.get("engine") != "h1_v2":
        return {}
    try:
        from ocr.h1_v2.column_alignment import derive

        try:
            image = resolve_image(page)
            data = image.read_bytes() if image else None
        except OSError:
            data = None
        result = derive(page, blocks, version, data)
        result.update(experimental=True, default_view="continuous")
    except Exception as exc:
        # Optional evidence must never block reading a saved page.
        logger.warning("H1-v2 column evidence unavailable (%s)", type(exc).__name__)
        result = None
    payload = {"column_alignment": result}
    if reviews is not None:
        from app.column_review import review_items
        payload["ocr_review_items"] = review_items(page, result, reviews)
    return payload
