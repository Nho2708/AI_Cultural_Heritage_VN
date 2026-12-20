"""Dịch vụ sinh cấu hình JSON mô hình 3D Three.js (custom-scene) bằng Gemini Vision."""
from __future__ import annotations

import base64
import json
import logging
import re
from urllib.parse import urlparse

import httpx

from ..config import Settings
from ..errors import InvalidInput
from ..llm.client import Llm
from ..llm.runner import Outcome, run_validated
from ..prompts import model3d as prompts
from ..schemas.common import Usage
from ..schemas.model3d import Generate3dRequest, Generate3dResponse

log = logging.getLogger("ai.model3d")

API_GENERATE_3D = "generate-3d-scene"
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_VALID_TYPES = {"box", "cylinder", "cone", "sphere", "torus", "arch", "roof"}
_VALID_MATS = {"plain", "stone", "brick", "courtyard", "roofTile", "water", "wood", "gold", "grass"}
_ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
_MAX_IMAGE_BYTES = 4 * 1024 * 1024
_IMAGE_TIMEOUT_SECONDS = 8.0


def _clamp(value: float, low: float, high: float) -> float:
    return round(max(low, min(high, float(value))), 3)


def _clean_hex(value: object, fallback: str) -> str:
    if isinstance(value, str) and _HEX_RE.match(value.strip()):
        return value.strip()
    return fallback


async def _fetch_image_inline(image_url: str | None) -> tuple[str, str] | None:
    """Tải ảnh đại diện di sản (http/https, tối đa 4 MB) để gửi inlineData cho Gemini Vision. Lỗi mạng thì bỏ qua an toàn."""
    if not image_url:
        return None
    url = image_url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=_IMAGE_TIMEOUT_SECONDS) as client:
            async with client.stream("GET", url) as response:
                if response.status_code != 200:
                    return None
                mime = (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if mime not in _ALLOWED_IMAGE_TYPES:
                    return None
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > _MAX_IMAGE_BYTES:
                        return None
                    chunks.append(chunk)
                raw = b"".join(chunks)
                if not raw:
                    return None
                return mime, base64.b64encode(raw).decode("ascii")
    except httpx.HTTPError as exc:
        log.warning("Không tải được ảnh tham khảo để dựng 3D: %s", exc)
        return None


def _validate_scene(data: object, req: Generate3dRequest) -> Outcome:
    if not isinstance(data, dict):
        return Outcome(problems=["Kết quả không phải đối tượng JSON."])
    raw_parts = data.get("parts")
    if not isinstance(raw_parts, list) or len(raw_parts) < 4:
        return Outcome(problems=["Danh sách `parts` phải có ít nhất 4 khối hình học."])

    clean_parts: list[dict] = []
    for item in raw_parts[: min(req.max_parts, 35)]:
        if not isinstance(item, dict):
            continue
        p_type = item.get("type")
        pos = item.get("pos")
        size = item.get("size")
        if p_type not in _VALID_TYPES or not isinstance(pos, list) or len(pos) != 3 or not isinstance(size, list) or len(size) < 2:
            continue
        try:
            part: dict = {
                "type": p_type,
                "pos": [_clamp(pos[0], -20, 20), _clamp(pos[1], -5, 25), _clamp(pos[2], -20, 20)],
                "size": [_clamp(v, 0.05, 30) for v in size[:4]],
                "color": _clean_hex(item.get("color"), "#8c8a82"),
            }
            if isinstance(item.get("name"), str) and item["name"].strip():
                part["name"] = item["name"].strip()[:40]
            if item.get("mat") in _VALID_MATS:
                part["mat"] = item["mat"]
            if isinstance(item.get("rot"), list) and len(item["rot"]) == 3:
                part["rot"] = [_clamp(v, -6.283, 6.283) for v in item["rot"]]
            if isinstance(item.get("scale"), list) and len(item["scale"]) == 3:
                part["scale"] = [_clamp(v, 0.05, 10) for v in item["scale"]]
            if isinstance(item.get("opacity"), (int, float)):
                part["opacity"] = _clamp(item["opacity"], 0.1, 1.0)
            if item.get("layer") in ("main", "toggle"):
                part["layer"] = item["layer"]
            clean_parts.append(part)
        except (TypeError, ValueError):
            continue

    if len(clean_parts) < 4:
        return Outcome(problems=["Không đủ khối hình học hợp lệ sau khi kiểm tra."])

    def _clean_cam(cam: object, default_pos: list[float], default_target: list[float]) -> dict:
        if isinstance(cam, dict):
            cp = cam.get("position")
            ct = cam.get("target")
            if isinstance(cp, list) and len(cp) == 3 and isinstance(ct, list) and len(ct) == 3:
                return {
                    "position": [_clamp(v, -30, 30) for v in cp],
                    "target": [_clamp(v, -20, 20) for v in ct],
                }
        return {"position": default_pos, "target": default_target}

    title = str(data.get("title") or req.heritage_name).strip()[:120] or req.heritage_name.strip()
    detail_label = str(data.get("detailLabel") or "Cận cảnh công trình").strip()[:60]
    sky_color = _clean_hex(data.get("skyColor"), "#f1ece2")
    hide_label = str(data.get("toggleHideLabel") or "Ẩn cảnh phụ").strip()[:40]
    show_label = str(data.get("toggleShowLabel") or "Hiện cảnh phụ").strip()[:40]

    scene_obj = {
        "template": "custom-scene",
        "title": title,
        "detailLabel": detail_label,
        "toggleLayer": {"hide": hide_label, "show": show_label},
        "camera": {
            "full": _clean_cam(data.get("cameraFull"), [7.5, 5.2, 8.8], [0, 2.2, 0]),
            "detail": _clean_cam(data.get("cameraDetail"), [2.8, 2.8, 4.6], [0, 2.0, 0]),
        },
        "params": {
            "skyColor": sky_color,
            "parts": clean_parts,
        },
    }
    return Outcome(value=scene_obj, done=True)


async def generate_3d_scene(req: Generate3dRequest, llm: Llm, settings: Settings) -> Generate3dResponse:
    if not req.heritage_name.strip():
        raise InvalidInput("missing_heritage_name", "Thiếu tên di sản để dựng mô hình 3D.")

    inline_image = await _fetch_image_inline(req.image_url)
    images = [inline_image] if inline_image else ()

    result = await run_validated(
        llm,
        api=API_GENERATE_3D,
        system=prompts.SYSTEM_PROMPT,
        user=prompts.build_user_prompt(req, has_attached_image=bool(inline_image)),
        schema=prompts.scene_schema(),
        effort="low",
        max_tokens=4000,
        llm_timeout=settings.ai_llm_timeout_seconds,
        budget_seconds=settings.ai_budget_seconds,
        validate=lambda data: _validate_scene(data, req),
        images=images,
    )
    scene_obj: dict = result.value
    return Generate3dResponse(
        scene_config_json=json.dumps(scene_obj, ensure_ascii=False, separators=(",", ":")),
        suggested_title=scene_obj["title"],
        model=result.model,
        usage=Usage(input_tokens=result.usage.total_input, output_tokens=result.usage.output_tokens),
        used_fallback=False,
    )
