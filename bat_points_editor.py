"""
🦇 Points Editor: positive / negative points and a box, placed on the plate.

The editor (web/bat_points_editor.js, on web/bat_point_canvas.js) writes the
points and the box into hidden widgets, in plate pixels; this node turns them
into the outputs segmenters take: positive and negative coordinates as JSON,
a BBOX list, a box mask and the plate cropped to the first box. With bg_image
wired it also sends the first frame back to the editor.

Behaviour spec: docs/points-editor-spec.md. The outputs are pinned by
tests/verify_points_editor_golden.py, so saved workflows keep producing what
they always did.
"""

import base64
import json
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from .bat_ui_ref import stash_ui

# The editor never shows the plate bigger than this on its long edge, so a
# bigger preview would only weigh down the prompt history.
PREVIEW_MAX_DIM = 1024


def _json_list(raw):
    """A widget's JSON list, or [] for "", malformed text or another type
    (an API prompt can send anything)."""
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return value if isinstance(value, list) else []


def _points(raw, normalize, width, height):
    """[{x, y}] in whole plate pixels, or as fractions of the plate."""
    out = []
    for p in _json_list(raw):
        try:
            x, y = int(round(float(p["x"]))), int(round(float(p["y"])))
        except (KeyError, TypeError, ValueError):
            continue
        out.append({"x": x / width, "y": y / height} if normalize else {"x": x, "y": y})
    return out


def _boxes(raw):
    """Every complete box as (x_min, y_min, x_max, y_max); a box drawn from any
    corner reads the same. Incomplete entries ({} is "no box") are skipped."""
    out = []
    for b in _json_list(raw):
        if not isinstance(b, dict):
            continue
        try:
            xa, xb = int(b["startX"]), int(b["endX"])
            ya, yb = int(b["startY"]), int(b["endY"])
        except (KeyError, TypeError, ValueError):
            continue
        out.append((min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)))
    return out


def _editor_payload(frame):
    """The first frame as the JPEG the editor draws, with the plate's true
    size: the editor's coordinates are plate pixels, whatever the preview's."""
    if frame.shape[-1] < 3:           # grey (+alpha): grey to RGB
        frame = frame[..., :1].repeat(1, 1, 3)
    rgb = (frame[..., :3].clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
    img = Image.fromarray(np.ascontiguousarray(rgb), "RGB")
    full_w, full_h = img.size
    if max(full_w, full_h) > PREVIEW_MAX_DIM:
        r = PREVIEW_MAX_DIM / max(full_w, full_h)
        img = img.resize((max(1, round(full_w * r)), max(1, round(full_h * r))), Image.BILINEAR)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return {"bg_image": [base64.b64encode(buf.getvalue()).decode("ascii")],
            "bg_w": [full_w], "bg_h": [full_h]}


class BatPointsEditor:
    @classmethod
    def INPUT_TYPES(cls):
        # Names, order and formats are what saved workflows hold: keep them.
        return {
            "required": {
                "points_store": ("STRING", {"multiline": False, "advanced": True}),
                "coordinates": ("STRING", {"multiline": False, "socketless": True, "advanced": True}),
                "neg_coordinates": ("STRING", {"multiline": False, "socketless": True, "advanced": True}),
                "bbox_store": ("STRING", {"multiline": False, "advanced": True}),
                "bboxes": ("STRING", {"multiline": False, "socketless": True, "advanced": True}),
                "bbox_format": (["xyxy", "xywh"],),
                # Up to 16384: the coordinate space is the plate's own size.
                "width": ("INT", {"default": 512, "min": 8, "max": 16384, "step": 8}),
                "height": ("INT", {"default": 512, "min": 8, "max": 16384, "step": 8}),
                "normalize": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "bg_image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "BBOX", "MASK", "IMAGE")
    RETURN_NAMES = ("positive_coords", "negative_coords", "bbox", "bbox_mask", "cropped_image")
    FUNCTION = "pointdata"
    CATEGORY = "BAT/Utility"
    DESCRIPTION = """
## Place points and a box on the plate

**Shift + click**: a positive point (green). **Shift + right click**: a negative point (red).
**Right click** a point or the box to delete it. **Ctrl + drag**: draw the box; drag inside
it to move it, drag a corner or an edge to resize it.

The picture comes from the bg_image input on the next run (its first frame), or paste,
drop or load an image onto the node.
"""

    def pointdata(self, points_store, bbox_store, width, height, coordinates, neg_coordinates,
                  normalize, bboxes, bbox_format="xyxy", bg_image=None):
        pos = _points(coordinates, normalize, width, height)
        neg = _points(neg_coordinates, normalize, width, height)
        boxes = _boxes(bboxes)
        # A box alone is a valid prompt; only an empty canvas is an error.
        if not pos and not boxes:
            raise ValueError("Nothing on the canvas. Shift+click to add positive points, "
                             "Shift+right-click for negative ones, or drag a box, before executing.")

        mask = np.zeros((height, width), dtype=np.uint8)
        for x0, y0, x1, y1 in boxes:
            mask[y0:y1, x0:x1] = 1
        mask = torch.from_numpy(mask).unsqueeze(0).float()

        bbox_out = ([(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes]
                    if bbox_format == "xywh" else list(boxes))

        if bg_image is None:
            cropped = torch.zeros(1, height, width, 3, dtype=torch.float32)
        elif boxes:
            x0, y0, x1, y1 = boxes[0]
            cropped = bg_image[:, y0:y1, x0:x1, :]
        else:
            cropped = bg_image

        result = (json.dumps(pos), json.dumps(neg), bbox_out, mask, cropped)
        if bg_image is None:
            return result
        # The plate goes to a sidecar so it stays out of the prompt history
        # (web/bat_ui_ref.js hands the editor the resolved dict).
        return {"ui": stash_ui(_editor_payload(bg_image[0])), "result": result}
