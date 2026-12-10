#!/usr/bin/env python
"""
🦇 Points Editor: the node's outputs, pinned before its rewrite.

The Points Editor is being rewritten (its code was a fork of KJNodes, GPL-3.0;
this pack is MIT). Saved workflows must keep producing exactly what they do
today, so this file records the current node's outputs for a fixed set of
inputs (tests/fixtures/points_editor_golden.json) and checks the node against
them: positive / negative coordinates, the BBOX list in both formats, the box
mask, the cropped image and the editor payload's plate size.

    python tests/verify_points_editor_golden.py            # check
    python tests/verify_points_editor_golden.py --record   # (re)write the fixture

Re-record only on purpose: a changed golden means saved workflows change.
"""

import hashlib
import importlib
import json
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
FIXTURE = os.path.join(HERE, "fixtures", "points_editor_golden.json")

_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


def load_node():
    pkg = types.ModuleType("batpkg")
    pkg.__path__ = [PACK]
    sys.modules["batpkg"] = pkg
    return importlib.import_module("batpkg.bat_points_editor").BatPointsEditor


def plate(h, w, c=3):
    """A deterministic plate: every pixel distinct, so a crop is identified exactly."""
    ys = torch.arange(h, dtype=torch.float32).view(1, h, 1, 1) / max(1, h - 1)
    xs = torch.arange(w, dtype=torch.float32).view(1, 1, w, 1) / max(1, w - 1)
    ch = torch.arange(c, dtype=torch.float32).view(1, 1, 1, c) / max(1, c)
    return ((ys * 0.6 + xs * 0.3 + ch * 0.1) % 1.0).contiguous()


def pts(*xy):
    return json.dumps([{"x": x, "y": y} for x, y in xy])


def boxes(*b):
    return json.dumps([{"startX": a, "startY": c, "endX": d, "endY": e} for a, c, d, e in b])


# (name, kwargs for pointdata, plate size or None)
CASES = [
    ("points only", dict(coordinates=pts((10, 20), (30.6, 40.4)), neg_coordinates="",
                         bboxes="[{}]", width=64, height=48), None),
    ("points + negatives, normalized", dict(coordinates=pts((16, 12)), neg_coordinates=pts((48, 36), (8, 8)),
                                            bboxes="[{}]", width=64, height=48, normalize=True), None),
    ("one box, xyxy, with plate", dict(coordinates=pts((20, 20)), neg_coordinates="",
                                       bboxes=boxes((10, 8, 40, 30)), width=64, height=48), (48, 64)),
    ("one box drawn backwards, xywh", dict(coordinates="", neg_coordinates="",
                                           bboxes=boxes((40, 30, 10, 8)), width=64, height=48,
                                           bbox_format="xywh"), (48, 64)),
    ("two boxes, xyxy", dict(coordinates=pts((5, 5)), neg_coordinates="",
                             bboxes=boxes((0, 0, 16, 16), (30, 20, 60, 44)), width=64, height=48), (48, 64)),
    ("box only (no points) is valid", dict(coordinates="", neg_coordinates="",
                                           bboxes=boxes((4, 4, 20, 12)), width=64, height=48), None),
    ("empty box entries are ignored", dict(coordinates=pts((1, 2)), neg_coordinates="",
                                           bboxes='[{}, {"startX": 3}]', width=64, height=48), None),
    ("RGBA plate", dict(coordinates=pts((10, 10)), neg_coordinates="",
                        bboxes=boxes((2, 2, 30, 20)), width=64, height=48), (48, 64, 4)),
    ("big plate (editor preview downscaled, true size sent)", dict(
        coordinates=pts((1000, 500)), neg_coordinates="", bboxes="[{}]",
        width=2048, height=1152), (1152, 2048)),
]


def digest(t):
    t = t.detach().to(torch.float32).contiguous().cpu()
    return {"shape": list(t.shape), "sha256": hashlib.sha256(t.numpy().tobytes()).hexdigest(),
            "sum": round(float(t.sum()), 4)}


def crop_record(crop, bg):
    """Where the crop sits in the plate, not a hash of its floats: the plate is
    built with float maths whose last bit can differ between CPUs (CI vs here),
    while the node's behaviour is exactly "this slice of the input"."""
    if bg is None:
        return {"zeros": list(crop.shape), "sum": round(float(crop.sum()), 4)}
    hit = (bg[0] == crop[0, 0, 0]).all(dim=-1).nonzero()
    y, x = (int(hit[0][0]), int(hit[0][1])) if len(hit) else (-1, -1)
    exact = bool(len(hit)) and torch.equal(crop, bg[:, y:y + crop.shape[1], x:x + crop.shape[2], :])
    return {"shape": list(crop.shape), "at": [y, x], "is_that_slice": exact}


def run_case(Node, kw, size):
    kw = dict(kw)
    kw.setdefault("normalize", False)
    kw.setdefault("bbox_format", "xyxy")
    bg = None
    if size is not None:
        bg = plate(*size[:2], size[2] if len(size) > 2 else 3)
    out = Node().pointdata("", "", kw.pop("width"), kw.pop("height"), kw.pop("coordinates"),
                           kw.pop("neg_coordinates"), kw.pop("normalize"), kw.pop("bboxes"),
                           kw.pop("bbox_format"), bg_image=bg)
    ui = None
    if isinstance(out, dict):
        ui = out.get("ui")
        out = out["result"]
    pos, neg, bbox, mask, crop = out
    rec = {"positive": json.loads(pos), "negative": json.loads(neg),
           "bbox": [list(b) for b in bbox], "mask": digest(mask), "cropped": crop_record(crop, bg)}
    if ui is not None:
        # The payload is a sidecar token; the plate size the editor works in is
        # what matters (the JPEG bytes can differ between Pillow versions).
        from batpkg.bat_ui_ref import load_ui
        res = load_ui(ui) or {}
        rec["editor"] = {"bg_w": res.get("bg_w"), "bg_h": res.get("bg_h")}
    return rec


def main():
    Node = load_node()
    record = "--record" in sys.argv
    with torch.inference_mode():
        got = {name: run_case(Node, kw, size) for name, kw, size in CASES}
    if record:
        os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
        with open(FIXTURE, "w", encoding="utf-8") as f:
            json.dump(got, f, indent=1, sort_keys=True)
        print(f"recorded {len(got)} cases into {os.path.relpath(FIXTURE, PACK)}")
        return
    want = json.load(open(FIXTURE, encoding="utf-8"))
    print("Points Editor outputs vs the pinned goldens")
    check("same cases as the fixture", sorted(got) == sorted(want), f"{sorted(set(got) ^ set(want))}")
    for name in sorted(want):
        if name in got:
            for key in sorted(want[name]):
                check(f"{name}: {key}", got[name].get(key) == want[name][key],
                      f"got {got[name].get(key)!r}, want {want[name][key]!r}")
    if _failures:
        print(f"\nFAILED {len(_failures)}")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
