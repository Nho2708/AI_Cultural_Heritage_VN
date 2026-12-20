"""Lược đồ yêu cầu và phản hồi cho API sinh mô hình 3D Three.js (custom-scene)."""
from __future__ import annotations

from pydantic import Field

from .common import CamelModel, Usage


class Generate3dRequest(CamelModel):
    heritage_name: str
    short_description: str | None = None
    heritage_type: str | None = None
    image_url: str | None = None
    user_prompt: str | None = None
    max_parts: int = Field(default=35, ge=5, le=60)


class Generate3dResponse(CamelModel):
    scene_config_json: str
    suggested_title: str
    model: str = ""
    usage: Usage = Field(default_factory=Usage)
    used_fallback: bool = False
