"""Shape abstractions shared by the scheduler, cost model, and profiler."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Literal


ShapeType = Literal["image", "video"]


@dataclass(frozen=True)
class ShapeSpec:
    """Unified image/video shape description.

    `height`, `width`, and `frames` describe the input sample. Latent dimensions are derived with
    conservative ceiling division so odd sizes still reserve enough memory.
    """

    shape_type: ShapeType
    height: int
    width: int
    frames: int = 1
    text_tokens: int = 77
    name: str = ""
    latent_downsample: int = 8
    latent_time_downsample: int = 1
    fps_bucket: str | None = None

    def __post_init__(self) -> None:
        if self.shape_type not in ("image", "video"):
            raise ValueError(f"unsupported shape_type: {self.shape_type!r}")
        if self.height <= 0 or self.width <= 0:
            raise ValueError("height and width must be positive")
        if self.frames <= 0:
            raise ValueError("frames must be positive")
        if self.shape_type == "image" and self.frames != 1:
            raise ValueError("image shapes must use frames=1")
        if self.latent_downsample <= 0 or self.latent_time_downsample <= 0:
            raise ValueError("latent downsample factors must be positive")

    @property
    def latent_height(self) -> int:
        return ceil(self.height / self.latent_downsample)

    @property
    def latent_width(self) -> int:
        return ceil(self.width / self.latent_downsample)

    @property
    def latent_frames(self) -> int:
        return ceil(self.frames / self.latent_time_downsample)

    @property
    def spatial_tokens(self) -> int:
        return self.latent_height * self.latent_width

    @property
    def latent_tokens(self) -> int:
        return self.latent_frames * self.spatial_tokens

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def is_video(self) -> bool:
        return self.shape_type == "video"

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        if self.is_video:
            return f"{self.frames}x{self.height}x{self.width}"
        return f"{self.height}x{self.width}"

    def compact_dict(self) -> dict[str, int | float | str | None]:
        return {
            "type": self.shape_type,
            "name": self.name or self.label,
            "height": self.height,
            "width": self.width,
            "frames": self.frames,
            "latent_height": self.latent_height,
            "latent_width": self.latent_width,
            "latent_frames": self.latent_frames,
            "latent_tokens": self.latent_tokens,
            "aspect_ratio": round(self.aspect_ratio, 4),
            "fps_bucket": self.fps_bucket,
        }
