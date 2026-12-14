"""Independent Layout V2 records; geometry is supplied, never inferred.

Boxes are lists [x1, y1, x2, y2] with half-open bounds, in floating-point
pixel coordinates. Unless identified otherwise by coordinate_space, geometry
is in the original image. Matrices are 3 x 3 lists in homogeneous coordinates.
Optional ink and crop boxes are independent of structural boxes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


REGION_TYPES = (
    "column", "main", "double", "right", "left", "single_right",
    "single_left", "single_unknown", "blank", "unknown",
)


def _json(value: Any, **kwargs: Any) -> str:
    return json.dumps(value, allow_nan=False, ensure_ascii=False, **kwargs)


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def stable_id(*parts: Any) -> str:
    """SHA-256 of a canonical JSON array of JSON-compatible parts.

    Part boundaries and JSON types are preserved; dictionary keys are sorted.
    """
    payload = _json(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class _Record:
    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        _json(result)  # Reject non-finite numbers, including in nested metadata.
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        _json(data)
        return cls(**data)

    def to_json(self, *, indent: int | None = None) -> str:
        return _json(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, data: str):
        return cls.from_dict(json.loads(data, parse_constant=_reject_constant))


@dataclass
class HalfPage(_Record):
    half_page_id: str
    transform_id: str
    bbox: list[float]
    original_size: list[float]
    deskew_size: list[float]
    original_to_half: list[list[float]]
    half_to_deskew: list[list[float]]
    forward: list[list[float]]
    inverse: list[list[float]]
    angle: float = 0.0
    translation: list[float] = field(default_factory=list)
    padding: list[float] = field(default_factory=list)


@dataclass
class Region(_Record):
    region_id: str
    region_type: str
    bbox: list[float]
    quad: list[list[float]] | None = None
    deskew_bbox: list[float] | None = None
    ink_bbox: list[float] | None = None
    layout_bbox: list[float] | None = None
    crop_bbox: list[float] | None = None
    coordinate_space: dict[str, str] = field(default_factory=dict)
    transform_id: str | None = None
    half_page_id: str | None = None
    physical_column_id: str | None = None
    parent_region_id: str | None = None
    group_id: str | None = None
    right_id: str | None = None
    left_id: str | None = None
    reading_order: int | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    geometry_confidence: float | None = None
    status: str = "partial"
    pending_reasons: list[str] = field(default_factory=list)
    text: str | None = None


@dataclass
class LayoutResult(_Record):
    page_id: str
    image_sha256: str
    image_width: int
    image_height: int
    engine_version: str = ""
    status: str = "partial"
    config: dict[str, Any] = field(default_factory=dict)
    halves: list[HalfPage] = field(default_factory=list)
    detections: list[dict[str, Any]] = field(default_factory=list)
    stage8: dict[str, Any] = field(default_factory=dict)
    geometry: dict[str, Any] = field(default_factory=dict)
    candidates: list[Region] = field(default_factory=list)
    regions: list[Region] = field(default_factory=list)
    reading_order: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    crop_index: list[dict[str, Any]] = field(default_factory=list)
    audit: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        _json(data)
        values = dict(data)
        for key, record in (("halves", HalfPage), ("candidates", Region),
                            ("regions", Region)):
            if key in values:
                values[key] = [record.from_dict(item) for item in values[key]]
        return cls(**values)
