"""Kiểm thử sinh mô hình 3D Three.js (custom-scene) bằng Gemini Vision."""
from __future__ import annotations

import json

import pytest

from app.config import Settings
from app.llm.client import LlmResult, TokenUsage
from app.llm.gemini import GeminiLlm
from app.schemas.model3d import Generate3dRequest
from app.services.model3d import _validate_scene, generate_3d_scene


class _FakeLlm:
    model = "fake-gemini-vision"

    def __init__(self, payload: dict):
        self._payload = payload
        self.received_images: tuple = ()

    async def complete_json(self, **kwargs):
        self.received_images = tuple(kwargs.get("images") or ())
        return LlmResult(self._payload, TokenUsage(input_tokens=300, output_tokens=500), self.model)


def _sample_scene() -> dict:
    return {
        "title": "Chùa Cổ Lễ",
        "detailLabel": "Cận cảnh tháp Cửu Phẩm",
        "toggleHideLabel": "Ẩn hồ",
        "toggleShowLabel": "Hiện hồ",
        "skyColor": "#eef2f0",
        "cameraFull": {"position": [7.5, 5.2, 9.0], "target": [0, 2.5, 0]},
        "cameraDetail": {"position": [2.8, 3.0, 4.5], "target": [0, 2.5, 0]},
        "parts": [
            {"type": "cylinder", "pos": [0, -0.1, 0], "size": [6.5, 6.8, 0.2, 32], "color": "#3a6e64", "mat": "water", "layer": "toggle"},
            {"type": "box", "pos": [0, 0.2, 0], "size": [4.0, 0.4, 4.0], "color": "#94978f", "mat": "stone"},
            {"type": "cylinder", "pos": [0, 1.4, 0], "size": [1.1, 1.2, 2.0, 8], "color": "#c8a762", "mat": "brick"},
            {"type": "roof", "pos": [0, 2.6, 0], "size": [0.8, 1.6, 0.5, 8], "color": "#a23c24", "mat": "roofTile"},
            {"type": "cone", "pos": [0, 3.2, 0], "size": [0.25, 0.8, 12], "color": "#d4af37", "mat": "gold"},
        ],
    }


def test_gemini_payload_includes_inline_image():
    llm = GeminiLlm(api_key="test-key", model="gemini-3.8-flash")
    payload = llm._payload("sys", "user", {"type": "object"}, "low", 1000, images=[("image/jpeg", "YWJj")])
    parts = payload["contents"][0]["parts"]
    assert len(parts) == 2
    assert parts[0] == {"text": "user"}
    assert parts[1] == {"inlineData": {"mimeType": "image/jpeg", "data": "YWJj"}}


def test_validate_scene_returns_outcome():
    req = Generate3dRequest(heritage_name="Chùa Cổ Lễ")
    bad = _validate_scene({"parts": []}, req)
    assert bad.done is False
    assert bad.problems

    good = _validate_scene(_sample_scene(), req)
    assert good.done is True
    assert good.value["template"] == "custom-scene"
    assert len(good.value["params"]["parts"]) == 5


@pytest.mark.asyncio
async def test_generate_3d_scene_attaches_image_and_returns_valid_json(monkeypatch):
    async def _fake_fetch(_url):
        return ("image/jpeg", "YWJj")

    monkeypatch.setattr("app.services.model3d._fetch_image_inline", _fake_fetch)
    llm = _FakeLlm(_sample_scene())
    req = Generate3dRequest(heritage_name="Chùa Cổ Lễ", image_url="https://example.com/co-le.jpg")
    res = await generate_3d_scene(req, llm, Settings(ai_internal_key="k"))

    assert llm.received_images == (("image/jpeg", "YWJj"),)
    assert res.used_fallback is False
    assert res.model == "fake-gemini-vision"
    parsed = json.loads(res.scene_config_json)
    assert parsed["template"] == "custom-scene"
    assert parsed["title"] == "Chùa Cổ Lễ"
