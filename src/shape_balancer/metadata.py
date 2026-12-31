"""Real media metadata ingestion for actual training runs."""

from __future__ import annotations

import csv
import json
import math
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

from shape_balancer.scheduler import BucketSpec
from shape_balancer.shapes import ShapeSpec


MediaType = Literal["image", "video"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}


@dataclass(frozen=True)
class MediaRecord:
    path: str
    media_type: MediaType
    height: int
    width: int
    frames: int = 1
    text_tokens: int = 77
    bucket_id: str = ""

    def shape(self) -> ShapeSpec:
        return ShapeSpec(
            "video" if self.media_type == "video" else "image",
            height=self.height,
            width=self.width,
            frames=self.frames,
            text_tokens=self.text_tokens,
            name=Path(self.path).name,
        )

    def as_dict(self) -> dict[str, int | str]:
        return {
            "path": self.path,
            "media_type": self.media_type,
            "height": self.height,
            "width": self.width,
            "frames": self.frames,
            "text_tokens": self.text_tokens,
            "bucket_id": self.bucket_id,
        }


def scan_media(
    roots: Iterable[str | Path],
    *,
    limit: int | None = None,
    recursive: bool = True,
    default_video_frames: int = 16,
) -> list[MediaRecord]:
    records: list[MediaRecord] = []
    for root in roots:
        path = Path(root)
        candidates = _iter_media_files(path, recursive=recursive)
        for media_path in candidates:
            record = probe_media(media_path, default_video_frames=default_video_frames)
            if record:
                records.append(record)
                if limit is not None and len(records) >= limit:
                    return records
    return records


def probe_media(path: str | Path, *, default_video_frames: int = 16) -> MediaRecord | None:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        dimensions = image_dimensions(path)
        if not dimensions:
            return None
        width, height = dimensions
        return MediaRecord(str(path), "image", height=height, width=width)
    if suffix in VIDEO_EXTENSIONS:
        metadata = video_metadata(path)
        if not metadata:
            return None
        width, height, frames = metadata
        return MediaRecord(
            str(path),
            "video",
            height=height,
            width=width,
            frames=frames or default_video_frames,
        )
    return None


def image_dimensions(path: str | Path) -> tuple[int, int] | None:
    path = Path(path)
    with path.open("rb") as handle:
        header = handle.read(32)
        if header.startswith(b"\x89PNG\r\n\x1a\n"):
            width, height = struct.unpack(">II", header[16:24])
            return width, height
        if header[:2] == b"\xff\xd8":
            return _jpeg_dimensions(path)
    return None


def video_metadata(path: str | Path) -> tuple[int, int, int] | None:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,duration,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    try:
        output = subprocess.check_output(command, text=True, timeout=8)
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    payload = json.loads(output)
    streams = payload.get("streams") or []
    if not streams:
        return None
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if width <= 0 or height <= 0:
        return None
    frames = _parse_frame_count(stream)
    return width, height, frames


def load_metadata(path: str | Path) -> list[MediaRecord]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return [_record_from_dict(row) for row in csv.DictReader(handle)]
    with path.open(encoding="utf-8") as handle:
        return [_record_from_dict(json.loads(line)) for line in handle if line.strip()]


def write_metadata(records: Iterable[MediaRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.as_dict(), sort_keys=True) + "\n")


def records_to_buckets(
    records: list[MediaRecord],
    *,
    max_buckets: int = 12,
    bucket_multiple: int = 64,
    max_image_size: int = 1024,
    max_video_size: int = 768,
    max_video_frames: int = 32,
    image_token_budget: int = 32_768,
    video_token_budget: int = 131_072,
) -> tuple[list[BucketSpec], dict[str, list[MediaRecord]]]:
    grouped: dict[str, list[MediaRecord]] = {}
    shapes: dict[str, ShapeSpec] = {}
    for record in records:
        shape = _bucket_shape(
            record,
            bucket_multiple=bucket_multiple,
            max_image_size=max_image_size,
            max_video_size=max_video_size,
            max_video_frames=max_video_frames,
        )
        bucket_id = _bucket_id(shape)
        grouped.setdefault(bucket_id, []).append(record)
        shapes[bucket_id] = shape

    selected = sorted(grouped, key=lambda key: len(grouped[key]), reverse=True)[:max_buckets]
    selected_total = sum(len(grouped[key]) for key in selected)
    buckets = []
    selected_records = {}
    for bucket_id in selected:
        shape = shapes[bucket_id]
        probability = len(grouped[bucket_id]) / selected_total
        token_budget = video_token_budget if shape.is_video else image_token_budget
        batch_size = max(1, token_budget // max(1, shape.latent_tokens))
        if shape.is_video:
            max_batch_size = max(2, min(6, batch_size * 2))
            batch_size = min(batch_size, 4)
            parallel_mode = "sp" if shape.latent_tokens >= 32_768 else "dp"
            sp_shards = 2 if parallel_mode == "sp" else 1
        else:
            max_batch_size = max(4, min(16, batch_size * 2))
            batch_size = min(batch_size, 8)
            parallel_mode = "dp"
            sp_shards = 1
        buckets.append(
            BucketSpec(
                bucket_id=bucket_id,
                shape=shape,
                target_probability=probability,
                batch_size=batch_size,
                min_batch_size=1,
                max_batch_size=max_batch_size,
                parallel_mode=parallel_mode,
                sp_shards=sp_shards,
            )
        )
        selected_records[bucket_id] = [
            MediaRecord(
                path=record.path,
                media_type=record.media_type,
                height=record.height,
                width=record.width,
                frames=record.frames,
                text_tokens=record.text_tokens,
                bucket_id=bucket_id,
            )
            for record in grouped[bucket_id]
        ]
    return buckets, selected_records


def _iter_media_files(root: Path, *, recursive: bool) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    iterator = root.rglob("*") if recursive else root.glob("*")
    for path in iterator:
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            yield path


def _jpeg_dimensions(path: Path) -> tuple[int, int] | None:
    with path.open("rb") as handle:
        handle.read(2)
        while True:
            marker_start = handle.read(1)
            if not marker_start:
                return None
            if marker_start != b"\xff":
                continue
            marker = handle.read(1)
            while marker == b"\xff":
                marker = handle.read(1)
            if marker in {b"\xc0", b"\xc1", b"\xc2", b"\xc3", b"\xc5", b"\xc6", b"\xc7", b"\xc9", b"\xca", b"\xcb", b"\xcd", b"\xce", b"\xcf"}:
                handle.read(3)
                height, width = struct.unpack(">HH", handle.read(4))
                return width, height
            segment_length_bytes = handle.read(2)
            if len(segment_length_bytes) != 2:
                return None
            segment_length = struct.unpack(">H", segment_length_bytes)[0]
            handle.seek(max(0, segment_length - 2), 1)


def _parse_frame_count(stream: dict[str, object]) -> int:
    raw_frames = stream.get("nb_frames")
    if raw_frames and str(raw_frames).isdigit():
        return int(str(raw_frames))
    duration = float(stream.get("duration") or 0.0)
    rate = _parse_rate(str(stream.get("r_frame_rate") or "0/1"))
    if duration > 0 and rate > 0:
        return max(1, int(round(duration * rate)))
    return 0


def _parse_rate(raw: str) -> float:
    if "/" not in raw:
        return float(raw or 0)
    numerator, denominator = raw.split("/", 1)
    denominator_value = float(denominator or 1)
    if denominator_value == 0:
        return 0.0
    return float(numerator or 0) / denominator_value


def _bucket_shape(
    record: MediaRecord,
    *,
    bucket_multiple: int,
    max_image_size: int,
    max_video_size: int,
    max_video_frames: int,
) -> ShapeSpec:
    max_size = max_video_size if record.media_type == "video" else max_image_size
    height, width = _scale_to_max(record.height, record.width, max_size)
    height = max(bucket_multiple, _round_up(height, bucket_multiple))
    width = max(bucket_multiple, _round_up(width, bucket_multiple))
    frames = 1
    if record.media_type == "video":
        frames = min(max_video_frames, max(1, _round_up(record.frames, 8)))
    return ShapeSpec(
        "video" if record.media_type == "video" else "image",
        height=height,
        width=width,
        frames=frames,
        text_tokens=record.text_tokens,
        name=f"{record.media_type}_{frames}x{height}x{width}",
    )


def _bucket_id(shape: ShapeSpec) -> str:
    if shape.is_video:
        return f"video_f{shape.frames}_h{shape.height}_w{shape.width}"
    return f"image_h{shape.height}_w{shape.width}"


def _scale_to_max(height: int, width: int, max_size: int) -> tuple[int, int]:
    largest = max(height, width)
    if largest <= max_size:
        return height, width
    scale = max_size / largest
    return max(1, int(round(height * scale))), max(1, int(round(width * scale)))


def _round_up(value: int, multiple: int) -> int:
    return int(math.ceil(value / multiple) * multiple)


def _record_from_dict(row: dict[str, object]) -> MediaRecord:
    media_type = str(row.get("media_type") or row.get("type") or "image")
    if media_type not in {"image", "video"}:
        raise ValueError(f"unsupported media_type: {media_type}")
    return MediaRecord(
        path=str(row.get("path") or ""),
        media_type=media_type,  # type: ignore[arg-type]
        height=int(row.get("height") or 0),
        width=int(row.get("width") or 0),
        frames=int(row.get("frames") or 1),
        text_tokens=int(row.get("text_tokens") or 77),
        bucket_id=str(row.get("bucket_id") or ""),
    )

