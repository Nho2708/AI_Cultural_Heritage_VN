"""Prompt và lược đồ JSON cho tác vụ dựng mô hình 3D Three.js (custom-scene) từ thông tin di sản."""
from __future__ import annotations

from ..schemas.model3d import Generate3dRequest

SYSTEM_PROMPT = """Bạn là kiến trúc sư 3D chuyên tái hiện di sản văn hóa Việt Nam theo phong cách low-poly kiến trúc bằng Three.js.
Hãy phân tích KỸ tên, loại hình, mô tả và gợi ý của quản trị viên để dựng MỘT mô hình 3D RIÊNG BIỆT, ĐẶC TRƯNG cho đúng di sản đó — TUYỆT ĐỐI KHÔNG lặp lại một kiểu cho mọi di sản.

Hệ tọa độ:
- Đơn vị: mét. Trục Y hướng lên trời, mặt đất ở y = 0, tâm công trình ở x = 0, z = 0.
- Chiều cao tổng thể hợp lý: 4–10 mét. Chiều rộng/sâu: 4–12 mét.

Các loại khối (`type`) và kích thước (`size`):
- "box": [width, height, depth] — vị trí y là tâm khối (đặt trên đất thì y = height / 2).
- "cylinder": [radiusTop, radiusBottom, height, radialSegments] — dùng cho cột, tháp bát giác (8), hồ nước (32–48), bệ tròn.
- "cone": [radius, height, radialSegments] — dùng cho đỉnh tháp, núi, mái chóp.
- "sphere": [radius, widthSegments, heightSegments] — dùng cho vòm, đỉnh hồ lô, mai rùa (kèm `scale`).
- "torus": [radius, tube, radialSegments, tubularSegments] — dùng cho vành tròn, vòng cổ.
- "arch": [width, height, depth] — cửa vòm cuốn (pos.y là chân cửa).
- "roof": [topRadius, bottomRadius, height, sides] — mái ngói nhiều cạnh (4 = mái đình/chùa vuông, 8 = mái tháp bát giác).

Chất liệu (`mat`): "plain", "stone", "brick", "courtyard", "roofTile", "water", "wood", "gold", "grass".
- Chỉ dùng màu hex 6 ký tự dạng `#rrggbb`.
- Đặt `layer: "toggle"` cho nền sân/hồ/cổng phụ để người xem có thể ẩn/hiện khi soi cận công trình chính.
- Giữ mô hình cân đối, các khối xếp khít lên nhau (không lơ lửng vô lý), chọn 10–22 khối tiêu biểu nhất (ngắn gọn để phản hồi nhanh).
- `title`: tên tiếng Việt ngắn gọn, rõ nét cho mô hình.
- `detailLabel`: nhãn tiếng Việt cho nút góc nhìn cận cảnh (vd: "Cận cảnh tháp Cửu Phẩm", "Cận cảnh cổng vòm").
- `skyColor`: màu nền trời dịu nhẹ (vd: "#eef2f0", "#f4ede2", "#eaf1f5").
"""


def build_user_prompt(req: Generate3dRequest, *, has_attached_image: bool = False) -> str:
    lines = [
        f"Tên di sản: {req.heritage_name.strip()}",
    ]
    if req.heritage_type:
        lines.append(f"Loại hình: {req.heritage_type.strip()}")
    if req.short_description:
        lines.append(f"Mô tả ngắn: {req.short_description.strip()[:600]}")
    if has_attached_image:
        lines.append(
            "HÃY QUAN SÁT KỸ ẢNH ĐÍNH KÈM: bám sát hình dáng tổng thể, số tầng, kiểu mái (vuông/bát giác/cong), "
            "cửa vòm, màu sắc chủ đạo (tường, mái, cột, mặt nước/sân) và tỷ lệ kiến trúc thực tế của di sản trong ảnh."
        )
    if req.user_prompt:
        lines.append(f"Yêu cầu chi tiết từ quản trị viên: {req.user_prompt.strip()[:500]}")
    lines.append(f"Số khối tối đa: {min(req.max_parts, 35)}. Hãy trả về JSON đúng lược đồ.")
    return "\n".join(lines)


def scene_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["title", "detailLabel", "skyColor", "cameraFull", "cameraDetail", "parts"],
        "properties": {
            "title": {"type": "string"},
            "detailLabel": {"type": "string"},
            "toggleHideLabel": {"type": "string"},
            "toggleShowLabel": {"type": "string"},
            "skyColor": {"type": "string"},
            "cameraFull": {
                "type": "object",
                "additionalProperties": False,
                "required": ["position", "target"],
                "properties": {
                    "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "target": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                },
            },
            "cameraDetail": {
                "type": "object",
                "additionalProperties": False,
                "required": ["position", "target"],
                "properties": {
                    "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "target": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                },
            },
            "parts": {
                "type": "array",
                "minItems": 5,
                "maxItems": 35,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["type", "pos", "size", "color"],
                    "properties": {
                        "type": {"type": "string", "enum": ["box", "cylinder", "cone", "sphere", "torus", "arch", "roof"]},
                        "name": {"type": "string"},
                        "pos": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "size": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 4},
                        "rot": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "scale": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "color": {"type": "string"},
                        "mat": {"type": "string", "enum": ["plain", "stone", "brick", "courtyard", "roofTile", "water", "wood", "gold", "grass"]},
                        "opacity": {"type": "number"},
                        "layer": {"type": "string", "enum": ["main", "toggle"]},
                    },
                },
            },
        },
    }
