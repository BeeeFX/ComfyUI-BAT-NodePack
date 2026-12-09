#!/usr/bin/env python
"""
Checks for 🦇 Pose (bat_pose.py, bat_pose_runtime.py, bat_pose_models.py). CPU only.

1. **Pre/post-processing** on synthetic tensors: YOLOX letterbox, grid decode
   and NMS; SimCC decode; the crop affine and its inverse.
2. **The format**: COCO-17 -> 18-point order and the neck; the colour table,
   limb list and hand edges.
3. **The drawing**, pixel by pixel on a known skeleton: limb midpoints are the
   dimmed colour, joints the full colour, low-confidence points absent, widths
   follow line_scale and the output size; hands, face, animals.
4. **The outputs**: output_hw is Lines', the POSE_KEYPOINT dict shape, the
   animal black-frame path with its note.
5. **The downloader** (zip and plain) only installs verified bytes, and the
   pins match models/pose/.pins.txt when that is on disk.
6. **The unload hook** releases sessions through ComfyUI's free_memory; a
   CUDA session that fails to build falls back to the CPU once, not per frame.
7. **Real inference**, one CPU run per model on a person crop from the
   README's own screenshot (docs/assets), when the weights are on disk
   (BAT_POSE_MODELS, default /software/ml/models/pose); plus the node and its
   preview end to end.

    python tests/verify_pose.py
"""

import hashlib
import importlib.util
import io
import logging
import os
import sys
import tempfile
import types
import zipfile
from collections import OrderedDict

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["BAT_POSE_ORT_DEVICE"] = "cpu"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if "batpack" not in sys.modules:
    pkg = types.ModuleType("batpack")
    pkg.__path__ = [PACK]
    sys.modules["batpack"] = pkg
for _m in ("bat_ui_ref", "bat_lines_models", "bat_lines", "bat_pose_models",
           "bat_pose_runtime", "bat_pose"):
    if f"batpack.{_m}" not in sys.modules:
        _load(f"batpack.{_m}", os.path.join(PACK, f"{_m}.py"))
ui_ref = sys.modules["batpack.bat_ui_ref"]
lines = sys.modules["batpack.bat_lines"]
models = sys.modules["batpack.bat_pose_models"]
rt = sys.modules["batpack.bat_pose_runtime"]
pose = sys.modules["batpack.bat_pose"]

WEIGHTS = os.environ.get("BAT_POSE_MODELS", "/software/ml/models/pose")
FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILURES.append(name)


def p_for(**kw):
    p = pose._defaults()
    p.update(auto_download=False)
    p.update(kw)
    return p


# ---------------------------------------------------------------------------
# 1. Pre/post-processing
# ---------------------------------------------------------------------------

def test_letterbox():
    img = np.full((100, 200, 3), 7, np.uint8)
    out, ratio = rt.letterbox(img, 640)
    check("letterbox: 640x640, ratio from the long side", out.shape == (640, 640, 3) and ratio == 3.2)
    check("letterbox: frame in the top-left corner", (out[:320, :640] == 7).all())
    check("letterbox: padded with 114 below", (out[320:] == 114).all())


def _yolox_raw():
    raw = np.zeros((1, 8400, 85), np.float32)
    raw[0, :, 4] = 0.0           # objectness 0 everywhere

    def put(stride, gx, gy, cx_off, cy_off, w, h, obj, cls, cls_score):
        base = {8: 0, 16: 80 * 80, 32: 80 * 80 + 40 * 40}[stride]
        g = 640 // stride
        i = base + gy * g + gx
        raw[0, i, 0:2] = [cx_off, cy_off]
        raw[0, i, 2:4] = [np.log(w / stride), np.log(h / stride)]
        raw[0, i, 4] = obj
        raw[0, i, 5 + cls] = cls_score
        return i

    put(8, 10, 20, 0.5, 0.5, 50, 120, 0.9, 0, 0.8)     # person, centre (84, 164), score .72
    put(8, 11, 20, 0.5, 0.5, 50, 120, 0.9, 0, 0.5)     # same person, shifted 8 px: suppressed
    put(16, 30, 5, 0.0, 0.0, 40, 40, 0.5, 0, 0.1)      # a .05 person: under the 0.1 floor
    put(32, 15, 15, 0.5, 0.5, 96, 64, 0.8, 16, 0.75)   # a dog, centre (496, 496), .6
    put(32, 16, 15, 0.5, 0.5, 96, 64, 0.8, 15, 0.5)    # the same animal as a cat: one animal
    return raw


def test_yolox_decode_and_nms():
    raw = _yolox_raw()
    boxes, scores = rt.yolox_decode(raw, ratio=0.5)
    check("yolox decode: 8400 boxes x 80 classes", boxes.shape == (8400, 4) and scores.shape == (8400, 80))
    b, s = rt.select_boxes(boxes, scores, rt.PERSON_CLASSES)
    check("person: duplicate suppressed, sub-floor dropped", len(b) == 1, f"{len(b)} boxes")
    want = np.array([84 - 25, 164 - 60, 84 + 25, 164 + 60], np.float32) / 0.5
    check("person: box decoded through grid, stride and ratio", np.allclose(b[0], want, atol=1e-3),
          f"{b[0]} vs {want}")
    check("person: score = obj x cls", abs(s[0] - 0.72) < 1e-5, f"{s[0]}")
    b, s = rt.select_boxes(boxes, scores, rt.ANIMAL_CLASSES)
    check("animals: classes 14-23, class-agnostic NMS (dog + cat = one)", len(b) == 1 and abs(s[0] - 0.6) < 1e-5,
          f"{len(b)} {s}")
    b, s = rt.select_boxes(boxes, scores, rt.PERSON_CLASSES, frame_hw=(300, 150))
    check("boxes clip to the frame", b[0][2] <= 150 and b[0][3] <= 300, f"{b[0]}")
    # NMS on its own
    bx = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0, 0, 10, 5]], np.float32)
    sc = np.array([0.9, 0.8, 0.7, 0.95], np.float32)
    keep = rt.nms(bx, sc, 0.45)
    # IoU([0,0,10,5],[0,0,10,10]) = .5 > .45 -> box 0 goes; box 1 vs 3: 36/(50+100-36)=.32 stays
    check("nms keeps best first, drops IoU > 0.45", list(keep) == [3, 1, 2], str(list(keep)))
    check("nms of nothing", len(rt.nms(np.zeros((0, 4)), np.zeros((0,)))) == 0)
    b, _ = rt.select_boxes(boxes, scores, rt.PERSON_CLASSES, limit=0)
    check("limit 0 keeps nothing", len(b) == 0)


def test_simcc():
    n, k = 2, 3
    sx = np.zeros((n, k, 576), np.float32)
    sy = np.zeros((n, k, 768), np.float32)
    sx[0, 0, 100] = 0.9
    sy[0, 0, 301] = 0.4
    sx[1, 2, 575] = 2.0
    sy[1, 2, 0] = 1.5
    locs, sc = rt.simcc_decode(sx, sy)
    check("simcc: argmax / 2", tuple(locs[0, 0]) == (50.0, 150.5) and tuple(locs[1, 2]) == (287.5, 0.0))
    check("simcc: score = the smaller maximum", abs(sc[0, 0] - 0.4) < 1e-6 and abs(sc[1, 2] - 1.5) < 1e-6)
    check("simcc: shapes", locs.shape == (2, 3, 2) and sc.shape == (2, 3))


def test_crop_roundtrip():
    img = np.zeros((480, 640, 3), np.uint8)
    pt = (403, 217)
    cv2.circle(img, pt, 2, (255, 255, 255), -1)
    box = [350, 120, 470, 400]
    wh = (288, 384)
    c, s = rt.box_center_scale(box)
    check("box x1.25", np.allclose(s, [150, 350]) and np.allclose(c, [410, 260]))
    s = rt.fix_aspect(s, wh)
    check("padded to the model's ratio", abs(s[0] / s[1] - 288 / 384) < 1e-6 and s[1] == 350)
    m = rt.warp_matrix(c, s, wh)
    check("box centre -> input centre", np.allclose(m @ np.array([c[0], c[1], 1.0]), [144, 192]))
    cr = rt.crop(img, c, s, wh)
    ys, xs = np.nonzero(cr[:, :, 0] > 128)
    found = np.array([[xs.mean(), ys.mean()]], np.float32)
    back = rt.to_frame(found, wh, c, s)[0]
    check("crop -> to_frame round trip within 1 px", np.abs(back - pt).max() < 1.0, f"{back} vs {pt}")
    x = rt.to_input([cr, cr])
    check("to_input: (N, 3, H, W) float32, normalised", x.shape == (2, 3, 384, 288) and x.dtype == np.float32
          and abs(x[0, 0, 0, 0] - (0 - 123.675) / 58.395) < 1e-5)


# ---------------------------------------------------------------------------
# 2. The format
# ---------------------------------------------------------------------------

COCO = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "r_elb",
        "l_wri", "r_wri", "l_hip", "r_hip", "l_knee", "r_knee", "l_ank", "r_ank"]
OP18 = ["nose", "neck", "r_sho", "r_elb", "r_wri", "l_sho", "l_elb", "l_wri", "r_hip",
        "r_knee", "r_ank", "l_hip", "l_knee", "l_ank", "r_eye", "l_eye", "r_ear", "l_ear"]


def test_format_tables():
    m = pose.COCO17_TO_18
    check("COCO17 -> 18 by name", all((m[j] is None and OP18[j] == "neck") or COCO[m[j]] == OP18[j]
                                      for j in range(18)))
    k = np.arange(34, dtype=np.float32).reshape(17, 2)
    sc = np.linspace(0.5, 0.9, 17).astype(np.float32)
    pts, s18 = pose.body18(k, sc)
    check("neck = shoulders' midpoint", np.allclose(pts[1], (k[5] + k[6]) / 2))
    check("neck score = the weaker shoulder", abs(s18[1] - min(sc[5], sc[6])) < 1e-7)
    check("r_wrist comes from COCO 10", np.allclose(pts[4], k[10]) and s18[4] == sc[10])
    check("18 colours, red first, rose last", len(pose.COLORS) == 18 and pose.COLORS[0] == (255, 0, 0)
          and pose.COLORS[17] == (255, 0, 85) and pose.COLORS[12] == (0, 0, 255))
    check("17 limbs, as specified", pose.LIMBS == [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8),
                                                   (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (1, 0),
                                                   (0, 14), (14, 16), (0, 15), (15, 17)])
    check("20 hand edges from the wrist", len(pose.HAND_EDGES) == 20 and
          sum(1 for a, _ in pose.HAND_EDGES if a == 0) == 5)
    check("hand edge colours: HSV hue e/20", pose.hand_edge_color(0) == (255, 0, 0)
          and pose.hand_edge_color(10) == (0, 255, 255))
    check("16 animal limbs over 17 points", len(pose.ANIMAL_LIMBS) == 16 and
          {i for ab in pose.ANIMAL_LIMBS for i in ab} == set(range(17)))
    check("xinsr scale: 1 under 500, then 2 + side // 1000",
          [pose.xinsr_line_scale(r) for r in (256, 499, 512, 1024, 2048, 9000)] == [1, 1, 2, 3, 4, 7])


# ---------------------------------------------------------------------------
# 3. Drawing
# ---------------------------------------------------------------------------

# A standing figure in a 400x300 (h x w) processing frame, COCO-17 order.
FIG = {"nose": (150, 60), "l_eye": (160, 50), "r_eye": (140, 50), "l_ear": (172, 56), "r_ear": (128, 56),
       "l_sho": (200, 110), "r_sho": (100, 110), "l_elb": (230, 170), "r_elb": (70, 170),
       "l_wri": (240, 230), "r_wri": (60, 230), "l_hip": (185, 230), "r_hip": (115, 230),
       "l_knee": (190, 300), "r_knee": (110, 300), "l_ank": (195, 370), "r_ank": (105, 370)}


def figure(kind="body", score=0.9, n=1):
    k17 = np.array([FIG[c] for c in COCO], np.float32)
    if kind == "wholebody":
        k = np.zeros((133, 2), np.float32)
        k[:17] = k17
        k[17:23] = [(190, 380), (200, 380), (195, 372), (100, 380), (110, 380), (105, 372)]
        k[23:91] = np.stack([np.linspace(130, 170, 68), np.full(68, 75)], 1)
        hand = np.array([(0, 0)] + [(dx, 18 * j) for dx in (-12, -6, 0, 6, 12) for j in range(1, 5)],
                        np.float32)
        k[91:112] = hand + (240, 240)   # hands hang from the wrists
        k[112:133] = hand + (60, 240)
    else:
        k = k17
    sc = np.full((len(k),), score, np.float32)
    people = [{"box": [50, 40, 250, 380], "score": 0.95, "kpts": k.copy(), "scores": sc.copy()}
              for _ in range(n)]
    return {"kind": kind, "model": "x", "hw": (400, 300), "max_people": 10, "people": people, "whole": None}


def dim(c):
    return tuple(int(v * pose.LIMB_BRIGHTNESS) for v in c)


def test_drawing_body():
    an = figure("body")
    canvas, kp, found = pose.render(an, p_for(model="Body only (RTMPose-x)"))
    check("canvas: processing size, RGB uint8", canvas.shape == (400, 300, 3) and canvas.dtype == np.uint8)
    pts, _ = pose.body18(an["people"][0]["kpts"], an["people"][0]["scores"])
    ok = True
    for i, (a, b) in enumerate(pose.LIMBS):
        if i in (12, 13, 15):    # neck-nose, nose-eyes: short, joints cover the middle
            continue
        mid = ((pts[a] + pts[b]) / 2).round().astype(int)
        got = tuple(int(v) for v in canvas[mid[1], mid[0]])
        if got != dim(pose.COLORS[i]):
            ok = False
            print(f"      limb {i} {a}-{b} at {mid}: {got} != {dim(pose.COLORS[i])}")
    check("limb midpoints are their colour x 0.6", ok)
    ok = all(tuple(int(v) for v in canvas[int(pts[j][1]), int(pts[j][0])]) == pose.COLORS[j] for j in range(18))
    check("joints are their full colour, drawn over the limbs", ok)
    check("background is black", tuple(canvas[5, 5]) == (0, 0, 0) and tuple(canvas[395, 295]) == (0, 0, 0))
    # half-width 4: 9 px across the r_hip-r_knee limb (vertical-ish), 1 px wider at most
    row = canvas[265, :, :]
    across = np.nonzero((row == dim(pose.COLORS[7])).all(axis=1))[0]
    check("limb half-width 4 px at line_scale 1", 7 <= len(across) <= 10, f"{len(across)} px")
    c2, _, _ = pose.render(an, p_for(model="Body only (RTMPose-x)", line_scale=2.0))
    across2 = np.nonzero((c2[265] == dim(pose.COLORS[7])).all(axis=1))[0]
    check("line_scale 2 doubles it", 15 <= len(across2) <= 19, f"{len(across2)} px")

    an_low = figure("body")
    an_low["people"][0]["scores"][COCO.index("r_wri")] = 0.1
    c3, kp3, _ = pose.render(an_low, p_for(model="Body only (RTMPose-x)"))
    w = pts[4].astype(int)
    elbow_mid = ((pts[3] + pts[4]) / 2).round().astype(int)
    check("a point under confidence: no joint, no limb",
          tuple(c3[w[1], w[0]]) == (0, 0, 0) and tuple(c3[elbow_mid[1], elbow_mid[0]]) == (0, 0, 0))
    check("…and 0, 0, 0 in the keypoints", kp3["people"][0]["pose_keypoints_2d"][12:15] == [0.0, 0.0, 0.0])
    an_sh = figure("body")
    an_sh["people"][0]["scores"][COCO.index("l_sho")] = 0.1
    c4, _, _ = pose.render(an_sh, p_for(model="Body only (RTMPose-x)"))
    check("neck needs both shoulders", tuple(c4[int(pts[1][1]), int(pts[1][0])]) == (0, 0, 0))

    c5, kp5, _ = pose.render(an, p_for(model="Body only (RTMPose-x)"), out_hw=(800, 600))
    j = (pts[2] * 2).astype(int)
    check("output 2x: joints move with it", tuple(c5[j[1], j[0]]) == pose.COLORS[2])
    col = np.nonzero((c5[j[1], :] == pose.COLORS[2]).all(axis=1))[0]
    check("output 2x: radius follows (8 px)", 15 <= len(col) <= 18, f"{len(col)} px")
    check("output 2x: keypoints in output pixels",
          abs(kp5["people"][0]["pose_keypoints_2d"][6] - pts[2][0] * 2) < 0.01
          and kp5["canvas_width"] == 600 and kp5["canvas_height"] == 800)

    c6, kp6, found6 = pose.render(an, p_for(model="Body only (RTMPose-x)", detect_body=False))
    check("detect_body off: nothing drawn, 18 x (0, 0, 0)",
          c6.max() == 0 and kp6["people"][0]["pose_keypoints_2d"] == [0.0] * 54)
    empty = {"kind": "body", "model": "x", "hw": (400, 300), "max_people": 10, "people": [], "whole": None}
    c7, kp7, found7 = pose.render(empty, p_for())
    check("nobody: black frame, empty people", c7.max() == 0 and kp7["people"] == [] and not found7)
    lowbox = figure("body")
    lowbox["people"][0]["score"] = 0.2
    c8, kp8, _ = pose.render(lowbox, p_for(confidence=0.3))
    check("a detection under confidence is dropped", c8.max() == 0 and kp8["people"] == [])
    two = figure("body", n=3)
    _, kp9, _ = pose.render(two, p_for(max_people=2))
    check("max_people caps the subjects", len(kp9["people"]) == 2)


def test_drawing_wholebody():
    an = figure("wholebody")
    canvas, kp, _ = pose.render(an, p_for(model="DWPose-L"))
    k = an["people"][0]["kpts"]
    lh = k[91:112]
    mid = ((lh[2] + lh[3]) / 2).round().astype(int)     # edge 2 (thumb 2-3)
    check("hand edge in its HSV colour", tuple(int(v) for v in canvas[mid[1], mid[0]]) == pose.hand_edge_color(2),
          f"{tuple(canvas[mid[1], mid[0]])} vs {pose.hand_edge_color(2)}")
    tip = lh[20].astype(int)
    check("hand joints are blue", tuple(canvas[tip[1], tip[0]]) == (0, 0, 255))
    f = k[23 + 5].astype(int)
    check("face dots are white", tuple(canvas[f[1], f[0]]) == (255, 255, 255))
    p0 = kp["people"][0]
    check("JSON: 18 body, 70 face (68 + eyes), 21 + 21 hands, 6 feet",
          [len(p0[x]) for x in ("pose_keypoints_2d", "face_keypoints_2d", "hand_left_keypoints_2d",
                                "hand_right_keypoints_2d", "foot_keypoints_2d")] == [54, 210, 63, 63, 18])
    check("JSON: face 69 is the right eye", p0["face_keypoints_2d"][68 * 3:68 * 3 + 2] == [140.0, 50.0])
    check("JSON: left hand is COCO-WholeBody 91-111", p0["hand_left_keypoints_2d"][:2] == [240.0, 240.0])
    c2, kp2, _ = pose.render(an, p_for(model="DWPose-L", detect_hands=False, detect_face=False))
    check("hands/face off: not drawn, fixed-length zeros (21 / 21 / 70 x 3)",
          tuple(c2[tip[1], tip[0]]) == (0, 0, 0) and tuple(c2[f[1], f[0]]) == (0, 0, 0)
          and kp2["people"][0]["hand_left_keypoints_2d"] == [0.0] * 63
          and kp2["people"][0]["hand_right_keypoints_2d"] == [0.0] * 63
          and kp2["people"][0]["face_keypoints_2d"] == [0.0] * 210)
    body = figure("body")
    _, kp3, _ = pose.render(body, p_for(model="Body only (RTMPose-x)", detect_hands=True, detect_face=True))
    p3 = kp3["people"][0]
    check("body-only model: hands and face are zeros whatever the toggles, no feet",
          p3["face_keypoints_2d"] == [0.0] * 210 and p3["hand_right_keypoints_2d"] == [0.0] * 63
          and p3["hand_left_keypoints_2d"] == [0.0] * 63 and len(p3["pose_keypoints_2d"]) == 54
          and "foot_keypoints_2d" not in p3)
    # Every part reshapes to (n, 3) the way core's SDPose Draw Keypoints does,
    # whatever is switched off.
    shapes_ok = True
    for model, an_ in (("DWPose-L", figure("wholebody")), ("Body only (RTMPose-x)", figure("body"))):
        for off in ({}, {"detect_body": False}, {"detect_hands": False}, {"detect_face": False},
                    {"detect_body": False, "detect_hands": False, "detect_face": False}):
            _, kpx, _ = pose.render(an_, p_for(model=model, **off))
            per = kpx["people"][0]
            try:
                for key, n in (("pose_keypoints_2d", 18), ("face_keypoints_2d", 70),
                               ("hand_left_keypoints_2d", 21), ("hand_right_keypoints_2d", 21)):
                    np.array(per[key], np.float32).reshape(n, 3)
            except ValueError:
                shapes_ok = False
                print(f"      {model} {off}: {key} has {len(per[key])} values")
    check("every part reshapes to (n, 3) for every model / toggle combination", shapes_ok)
    check("JSON keys", set(kp) == {"people", "canvas_width", "canvas_height"})
    hi = figure("wholebody", score=5.0)
    _, kp4, _ = pose.render(hi, p_for(model="RTMW-l*"))
    check("JSON confidences clipped to 1 (RTMW's raw scores)", max(kp4["people"][0]["pose_keypoints_2d"][2::3]) == 1.0)


def _animal(score_box=0.8, whole_score=0.2):
    k = np.array([(140, 90), (160, 90), (150, 110), (150, 150), (150, 300), (120, 170), (115, 220),
                  (110, 270), (180, 170), (185, 220), (190, 270), (125, 310), (120, 340), (118, 380),
                  (175, 310), (180, 340), (182, 380)], np.float32)
    sc = np.full(17, 0.9, np.float32)
    people = [] if score_box is None else [{"box": [100, 80, 200, 390], "score": score_box, "kpts": k, "scores": sc}]
    whole = {"box": [0, 0, 300, 400], "score": 0.0, "kpts": k.copy(), "scores": np.full(17, whole_score, np.float32)}
    return {"kind": "animal", "model": "Animal (RTMPose AP-10K)", "hw": (400, 300), "max_people": 10,
            "people": people, "whole": whole}


def test_animals():
    p = p_for(model="Animal (RTMPose AP-10K)")
    canvas, kp, found = pose.render(_animal(), p)
    k = _animal()["people"][0]["kpts"]
    i = pose.ANIMAL_LIMBS.index((3, 4))
    mid = ((k[3] + k[4]) / 2).round().astype(int)
    check("animal limb neck-tail in its dimmed colour", tuple(int(v) for v in canvas[mid[1], mid[0]]) == dim(pose.COLORS[i]))
    check("animal joint 7 (front paw) full colour", tuple(canvas[int(k[7][1]), int(k[7][0])]) == pose.COLORS[7])
    check("animal JSON: one flat 17 x 3 list", found and set(kp) == {"animals", "canvas_width", "canvas_height"}
          and len(kp["animals"]) == 1 and len(kp["animals"][0]) == 51)
    c2, kp2, found2 = pose.render(_animal(score_box=None, whole_score=0.2), p)
    check("no animal + weak whole-frame attempt: black frame, empty list, not found",
          c2.max() == 0 and kp2["animals"] == [] and found2 is False)
    c3, kp3, found3 = pose.render(_animal(score_box=None, whole_score=0.5), p)
    check("no box, but the whole frame passes: drawn", found3 and c3.max() > 0 and len(kp3["animals"]) == 1)
    c4, _, found4 = pose.render(_animal(score_box=0.2, whole_score=0.2), p)
    check("a box under confidence falls back to the whole frame", c4.max() == 0 and found4 is False)
    _, _, found5 = pose.render(_animal(score_box=0.2, whole_score=0.2), p_for(model="Animal (RTMPose AP-10K)", confidence=0.15))
    check("…and lowering confidence brings the box back", found5)
    check("animal ignores the detect toggles", pose.parts_for("animal", {"detect_body": False})["body"])

    # The node: stub the analysis, two frames, one without an animal.
    saved = pose.analyse_frame
    calls = []

    def fake(frame, p_, floor=rt.SCORE_FLOOR):
        calls.append(floor)
        return _animal(score_box=None, whole_score=0.2) if len(calls) == 2 else _animal()
    saved_ensure = models.ensure
    try:
        pose.analyse_frame = fake
        models.ensure = lambda *a, **k: "/dev/null"
        res = pose.BatPose().run(torch.rand(3, 400, 300, 3), unique_id="7",
                                 model="Animal (RTMPose AP-10K)", match_input_size=False,
                                 output_resolution=0, resolution=300, preview_frame=2)
    finally:
        pose.analyse_frame = saved
        models.ensure = saved_ensure
    img, kps = res["result"]
    ui = ui_ref.load_ui(res["ui"]) or {}
    check("node: frame 1 black, frames 0 and 2 drawn",
          img[1].max() == 0 and img[0].max() > 0 and img[2].max() > 0)
    check("node: one keypoint dict per frame, frame 1 empty", len(kps) == 3 and kps[1]["animals"] == []
          and len(kps[0]["animals"]) == 1)
    check("node: says 'no animal found on frame 1'", (ui.get("note") or [""])[0] == "no animal found on frame 1",
          str(ui.get("note")))
    check("node: the preview frame keeps every box (floor 0.1), others need confidence",
          calls[2] == rt.SCORE_FLOOR and calls[0] == 0.3, str(calls))


# ---------------------------------------------------------------------------
# 4. Outputs
# ---------------------------------------------------------------------------

def test_outputs():
    check("output_hw is Lines' own", pose.output_hw is lines.output_hw)
    d = pose._defaults()
    check("defaults: DWPose-L, toggles on, 10 people, 0.3, 1.0, 512, match input",
          (d["model"], d["detect_body"], d["detect_hands"], d["detect_face"], d["max_people"],
           d["confidence"], d["line_scale"], d["resolution"], d["match_input_size"], d["output_resolution"])
          == ("DWPose-L", True, True, True, 10, 0.3, 1.0, 512, True, 0))
    spec = pose.BatPose.INPUT_TYPES()["required"]
    order = ["image", "model", "detect_body", "detect_hands", "detect_face", "max_people", "confidence",
             "line_scale", "resolution", "match_input_size", "output_resolution", "auto_download",
             "preview_frame"]
    check("widget order is the saved-workflow contract", list(spec)[:len(order)] == order, str(list(spec)))
    check("model dropdown", spec["model"][0] == ["DWPose-L", "RTMW-l*", "Body only (RTMPose-x)",
                                                 "Animal (RTMPose AP-10K)"])
    check("outputs IMAGE + POSE_KEYPOINT", pose.BatPose.RETURN_TYPES == ("IMAGE", "POSE_KEYPOINT"))
    check("category is Lines'", pose.BatPose.CATEGORY == lines.BatLines.CATEGORY)
    p = pose.params_from_request({"model": "nope", "confidence": 7, "max_people": "x", "line_scale": float("nan")})
    check("request params coerced and clamped", p["model"] == "DWPose-L" and p["confidence"] == 1.0
          and p["max_people"] == 10 and p["line_scale"] == 1.0, str(p))
    text = " ".join(str(v) for v in (pose.BatPose.DESCRIPTION, pose.BatPose.OUTPUT_TOOLTIPS,
                                     [s[1].get("tooltip", "") for s in spec.values() if len(s) > 1]))
    check("no 'OpenPose' in the UI text", "openpose" not in text.lower())


# ---------------------------------------------------------------------------
# 5. Downloader
# ---------------------------------------------------------------------------

class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _zip_bytes(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_downloader():
    onnx = b"pretend onnx" * 1000
    good = hashlib.sha256(onnx).hexdigest()
    zbytes = _zip_bytes({"rtm-x/end2end.onnx": onnx, "rtm-x/pipeline.json": b"{}"})
    zsha = hashlib.sha256(zbytes).hexdigest()
    saved = dict(models.MODELS)

    def serve(data):
        return lambda req, timeout=None: _Resp(data)

    try:
        with tempfile.TemporaryDirectory() as d:
            models.MODELS["z"] = {"path": "z/m.onnx", "url": "https://example.invalid/m.zip",
                                  "zip_sha256": zsha, "zip_size": len(zbytes),
                                  "sha256": good, "size": len(onnx), "licence": "x", "project": "x"}
            path = models.ensure("z", dirs=[d], _urlopen=serve(zbytes))
            check("zip: end2end.onnx extracted to <pose>/<subfolder>/<file>",
                  path == os.path.realpath(os.path.join(d, "z/m.onnx")) and open(path, "rb").read() == onnx)
            left = sorted(f for _, _, fs in os.walk(d) for f in fs)
            check("zip: only the model is left behind", left == ["m.onnx"], str(left))
            os.remove(path)

            models.MODELS["z"]["zip_sha256"] = "0" * 64
            try:
                models.ensure("z", dirs=[d], _urlopen=serve(zbytes))
                check("zip: a wrong archive checksum is refused", False)
            except RuntimeError as e:
                check("zip: a wrong archive checksum is refused", "wrong checksum" in str(e) and "end2end" in str(e))
            models.MODELS["z"].update(zip_sha256=zsha, sha256="1" * 64)
            try:
                models.ensure("z", dirs=[d], _urlopen=serve(zbytes))
                check("zip: a wrong model checksum is refused", False)
            except RuntimeError as e:
                check("zip: a wrong model checksum is refused", "extracted with the wrong checksum" in str(e))
            two = _zip_bytes({"a/end2end.onnx": onnx, "b/end2end.onnx": onnx})
            models.MODELS["z"].update(zip_sha256=hashlib.sha256(two).hexdigest(), sha256=good)
            try:
                models.ensure("z", dirs=[d], _urlopen=serve(two))
                check("zip: two end2end.onnx members are refused", False)
            except RuntimeError as e:
                check("zip: two end2end.onnx members are refused", "expected one" in str(e))
            left = [f for _, _, fs in os.walk(d) for f in fs]
            check("nothing is left behind after refused downloads", not left, str(left))

            models.MODELS["f"] = {"path": "f/m.onnx", "url": "https://example.invalid/m.onnx",
                                  "sha256": good, "size": len(onnx), "licence": "x", "project": "x"}
            path = models.ensure("f", dirs=[d], _urlopen=serve(onnx))
            check("plain file: verified and installed", open(path, "rb").read() == onnx)
            again = models.ensure("f", dirs=[d], _urlopen=lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
            check("a present file is found, not fetched again", again == os.path.join(d, "f/m.onnx"))
            models.MODELS["evil"] = dict(models.MODELS["f"], path="../escape.onnx")
            try:
                models.ensure("evil", dirs=[d], _urlopen=serve(onnx))
                check("a path outside models/pose is refused", False)
            except RuntimeError as e:
                check("a path outside models/pose is refused", "outside" in str(e))
            try:
                models.ensure("rtmw", auto_download=False, dirs=[d])
                check("auto_download off gives manual instructions", False)
            except RuntimeError as e:
                check("auto_download off gives manual instructions (zip: names the member)",
                      models.MODELS["rtmw"]["url"] in str(e) and "end2end.onnx" in str(e)
                      and models.MODELS["rtmw"]["path"] in str(e))
    finally:
        models.MODELS.clear()
        models.MODELS.update(saved)

    check("every model pinned by sha256", all(len(m["sha256"]) == 64 for m in models.MODELS.values()))
    check("every zip pinned by its own sha256",
          all(len(m["zip_sha256"]) == 64 for m in models.MODELS.values() if m["url"].endswith(".zip")))
    check("every runtime model has weights", all(v["key"] in models.MODELS for v in rt.MODELS.values())
          and rt.DETECTOR in models.MODELS)
    pins = os.path.join(WEIGHTS, ".pins.txt")
    if not os.path.isfile(pins):
        print("SKIP  no .pins.txt to compare the pins with")
        return
    rows = {}
    for line in open(pins, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            parts = line.split()
            rows[parts[0]] = dict(x.split("=", 1) for x in parts[1:])
    ok = True
    for key, m in models.MODELS.items():
        r = rows.get(m["path"])
        same = (r is not None and r["url"] == m["url"] and r["file_sha256"] == m["sha256"]
                and r["download_sha256"] == m.get("zip_sha256", m["sha256"]))
        if not same:
            ok = False
            print(f"      {key}: {r} vs {m}")
    check("pins match models/pose/.pins.txt (URL, download and file sha256)", ok and len(rows) == len(models.MODELS))


# ---------------------------------------------------------------------------
# 6. Unload hook
# ---------------------------------------------------------------------------

def test_unload_hook():
    calls = []
    mm = types.SimpleNamespace()
    mm.free = 10.0
    mm.get_free_memory = lambda device=None: mm.free
    mm.free_memory = lambda *a, **k: calls.append((a, k)) or ["unloaded"]
    check("hook installs", rt.install_unload_hook(mm) and mm.free_memory._bat_pose_hook)
    first = mm.free_memory
    rt.install_unload_hook(mm)
    check("…once", mm.free_memory is first)
    cuda = types.SimpleNamespace(type="cuda")
    saved = dict(rt._sessions)
    try:
        rt._sessions.clear()
        rt._sessions[("a.onnx", "CUDAExecutionProvider")] = object()
        rt._sessions[("b.onnx", "CPUExecutionProvider")] = object()
        r = mm.free_memory(5.0, cuda, keep_loaded=[])
        check("enough VRAM: nothing released, ComfyUI's call forwarded untouched",
              len(rt._sessions) == 2 and calls[-1] == ((5.0, cuda), {"keep_loaded": []}) and r == ["unloaded"])
        mm.free_memory(50.0, cuda)
        check("short of VRAM: the GPU session goes, the CPU one stays",
              list(rt._sessions) == [("b.onnx", "CPUExecutionProvider")])
        rt._sessions[("a.onnx", "CUDAExecutionProvider")] = object()
        mm.free_memory(1e30, None)     # unload_all_models()
        check("unload all: every session goes", not rt._sessions and len(calls) == 3)
        rt._sessions[("a.onnx", "CUDAExecutionProvider")] = object()
        mm.get_free_memory = lambda device=None: (_ for _ in ()).throw(RuntimeError("boom"))
        mm.free_memory(50.0, cuda)
        check("a failing check never blocks ComfyUI's unload", len(calls) == 4)
    finally:
        rt._sessions.clear()
        rt._sessions.update(saved)


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def test_cuda_fallback_cached():
    """A CUDA session that fails to build falls back to the CPU once, not per frame."""
    builds = []

    class FakeSession:
        def __init__(self, path, sess_options=None, providers=None, provider_options=None):
            builds.append(providers[0])
            if providers[0] == "CUDAExecutionProvider":
                raise RuntimeError("CUDA failure 999: no kernel image")
            self.providers = providers

    fake_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(),
        InferenceSession=FakeSession,
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    saved = dict(rt._sessions)
    orig = rt._ort, rt._comfy_mm, rt.weights.ensure, os.environ.get("BAT_POSE_ORT_DEVICE")
    handler = _ListHandler()
    rt.logger.addHandler(handler)
    try:
        rt._sessions.clear()
        rt._ort, rt._comfy_mm = (lambda: fake_ort), (lambda: None)
        rt.weights.ensure = lambda key, auto_download=True: f"/fake/{key}.onnx"
        os.environ.pop("BAT_POSE_ORT_DEVICE", None)
        got = [rt.session("yolox") for _ in range(300)]       # one call per frame
        cuda, cpu = builds.count("CUDAExecutionProvider"), builds.count("CPUExecutionProvider")
        check("a failed CUDA build is tried once over a 300-frame clip", cuda == 1, f"cuda builds={cuda}")
        check("…the CPU fallback is built once and reused", cpu == 1 and all(s is got[0] for s in got),
              f"cpu builds={cpu}")
        check("…with one warning", len(handler.records) == 1, f"warnings={len(handler.records)}")
        rt.release(reason="test")                             # ComfyUI's "Unload models"
        rt.session("yolox")
        check("unloading every model gives CUDA another try",
              builds.count("CUDAExecutionProvider") == cuda + 1, str(builds[-3:]))
    finally:
        rt.logger.removeHandler(handler)
        rt._ort, rt._comfy_mm, rt.weights.ensure = orig[:3]
        os.environ["BAT_POSE_ORT_DEVICE"] = orig[3] or "cpu"
        rt._sessions.clear()
        rt._sessions.update(saved)
        getattr(rt, "_cuda_failed", set()).clear()


# ---------------------------------------------------------------------------
# 7. Real inference (CPU)
# ---------------------------------------------------------------------------

def people_crop():
    """Four people on a train, from the README's own screenshot of 🦇 Video Loader."""
    im = cv2.imread(os.path.join(PACK, "docs", "assets", "bat-video-loader-combine.png"))
    if im is None:
        return None
    return np.ascontiguousarray(im[565:878, 155:845, ::-1])


def test_real_inference():
    if not all(os.path.isfile(os.path.join(WEIGHTS, m["path"])) for m in models.MODELS.values()):
        print(f"SKIP  real inference: the weights are not all in {WEIGHTS} (set BAT_POSE_MODELS)")
        return
    rgb = people_crop()
    if rgb is None:
        print("SKIP  real inference: docs/assets/bat-video-loader-combine.png not readable")
        return
    models.search_dirs = lambda: [WEIGHTS]       # read only; never download
    import onnxruntime as ort
    s = rt.session("yolox", auto_download=False)
    check("sessions run on the CPU here", s.get_providers()[0] == "CPUExecutionProvider", str(s.get_providers()))
    boxes, scores = rt.detect(rgb, rt.PERSON_CLASSES, auto_download=False)
    check("YOLOX finds the four people on the train", len(boxes[scores >= 0.3]) >= 4, f"{scores.round(2)}")
    tall = boxes[0]
    for label, info in rt.MODELS.items():
        if info["kind"] == "animal":
            continue
        an = rt.analyse(rgb, label, max_people=10, auto_download=False)
        p0 = an["people"][0]
        k = rt.num_keypoints(info["kind"])
        check(f"{label}: (K, 2) points + (K,) scores per person, K={k}",
              p0["kpts"].shape == (k, 2) and p0["scores"].shape == (k,) and len(an["people"]) >= 4)
        nose, l_hip, r_hip = p0["kpts"][0], p0["kpts"][11], p0["kpts"][12]
        inside = ((p0["kpts"][:17, 0] > tall[0] - 20) & (p0["kpts"][:17, 0] < tall[2] + 20)).all()
        check(f"{label}: standing man's nose above his hips, points in his box, confident head",
              nose[1] < min(l_hip[1], r_hip[1]) and inside and p0["scores"][0] > 0.5,
              f"nose {nose} hips {l_hip} {r_hip} score {p0['scores'][0]:.2f}")
        check(f"{label}: left shoulder on the image right (he faces us)", p0["kpts"][5][0] > p0["kpts"][6][0])
    med = {lb: float(np.median(rt.analyse(rgb, lb, auto_download=False)["people"][0]["scores"][:17]))
           for lb in ("DWPose-L", "RTMW-l*")}
    check("RTMW's scores are brought onto DWPose's scale (one confidence for both)",
          0.5 < med["RTMW-l*"] / med["DWPose-L"] < 2.0, str(med))
    an = rt.analyse(rgb, "Animal (RTMPose AP-10K)", auto_download=False)
    check("Animal: no animal detected on the train, whole-frame attempt (17 points)",
          an["people"] == [] and an["whole"]["kpts"].shape == (17, 2)
          and np.isfinite(an["whole"]["kpts"]).all())
    canvas, kp, found = pose.render(an, p_for(model="Animal (RTMPose AP-10K)"))
    mean = float(np.mean(an["whole"]["scores"]))
    check("Animal: black frame exactly when the whole-frame mean is under confidence",
          (not found and canvas.max() == 0 and kp["animals"] == []) if mean < 0.3 else found, f"mean {mean:.2f}")
    _ = ort

    # The node and its preview, end to end.
    frame = torch.from_numpy(rgb.astype(np.float32) / 255.0)
    batch = torch.stack([frame, torch.flip(frame, [1])])
    params = dict(model="DWPose-L", resolution=320, preview_frame=1, auto_download=False)
    res = pose.BatPose().run(batch, unique_id="99", **params)
    img, kps = res["result"]
    check("node: IMAGE at the input size, one dict per frame",
          tuple(img.shape) == (2, 313, 690, 3) and len(kps) == 2 and kps[0]["canvas_width"] == 690)
    check("node: people found and drawn", len(kps[0]["people"]) >= 4 and img[0].max() > 0.5)
    x0 = kps[0]["people"][0]["pose_keypoints_2d"][0]
    x1 = kps[1]["people"][0]["pose_keypoints_2d"][0]
    check("node: the flipped frame mirrors the nose", abs((690 - x0) - x1) < 6, f"{x0} {x1}")
    ui = ui_ref.load_ui(res["ui"]) or {}
    entry = pose._cache_get((ui.get("token") or [None])[0])
    check("node: preview frame and its detections cached", entry is not None and len(entry["analyses"]) == 1)
    if entry is None:
        return
    p = pose.params_from_request({**params})
    c, info = pose.render_preview(entry, p, 1)
    want = (img[1].numpy() * 255.0 + 0.5).astype(np.uint8)
    check("preview == node output, from the cache (no re-run)", np.array_equal(c, want) and not info["reran"], str(info))
    for change in ({"confidence": 0.6}, {"line_scale": 2.5}, {"detect_hands": False},
                   {"max_people": 1}, {"match_input_size": False}):
        c2, info2 = pose.render_preview(entry, pose.params_from_request({**params, **change}), 1)
        check(f"preview {change}: redraw only", not info2["reran"] and not np.array_equal(c2, c) or
              (not info2["reran"] and change == {"max_people": 1}))
    c3, info3 = pose.render_preview(entry, pose.params_from_request({**params, "confidence": 0.12}), 1)
    an_fresh = pose.analyse_frame(batch[1], pose.params_from_request({**params}))
    fresh, _, _ = pose.render(an_fresh, pose.params_from_request({**params, "confidence": 0.12}), (313, 690))
    check("preview: a lower confidence from the cache == a fresh run", np.array_equal(c3, fresh) and not info3["reran"])
    _, info4 = pose.render_preview(entry, pose.params_from_request({**params, "model": "Body only (RTMPose-x)"}), 1)
    check("preview: a model change re-runs", info4["reran"])
    _, info5 = pose.render_preview(entry, pose.params_from_request({**params, "max_people": 20}), 1)
    check("preview: more people than were looked for re-runs", info5["reran"])
    _, info6 = pose.render_preview(entry, pose.params_from_request({**params, "resolution": 256}), 1)
    check("preview: a resolution change re-runs", info6["reran"])
    released = rt.release(reason="test")
    check("sessions release", released >= 1 and not rt._sessions)


def test_preview_busy():
    """The preview must not run the ONNX models while a job is executing."""
    print("\n-- preview while a job runs")
    frame = torch.zeros(1, 32, 48, 3)
    entry = {"frame": frame[0], "batch": lambda: frame, "meta": {"frame": 0}, "analyses": OrderedDict()}
    p = p_for()
    calls = []
    orig_running, orig_analyse = pose._job_running, pose.analyse_frame
    pose.analyse_frame = lambda f, pp: calls.append(1) or {"kind": "person", "max_people": int(pp["max_people"]),
                                                           "people": [], "size": (32, 48)}
    try:
        pose._job_running = lambda: True
        try:
            pose.render_preview(entry, p, 0)
            check("a re-run is refused while a job runs", False)
        except pose.PreviewBusy:
            check("a re-run is refused while a job runs", not calls)
        pose._job_running = lambda: False
        try:
            pose.render_preview(entry, p, 0)
        except Exception:
            pass     # the stub analysis may not draw; only the call matters here
        check("it runs once the queue is idle", len(calls) == 1)
        pose._job_running = lambda: True
        calls.clear()
        try:
            pose.render_preview(entry, p, 0)
            refused = False
        except pose.PreviewBusy:
            refused = True
        except Exception:
            refused = False
        check("a redraw from cached detections still works during a job", not refused and not calls)
    finally:
        pose._job_running, pose.analyse_frame = orig_running, orig_analyse


if __name__ == "__main__":
    test_letterbox()
    test_yolox_decode_and_nms()
    test_simcc()
    test_crop_roundtrip()
    test_format_tables()
    test_drawing_body()
    test_drawing_wholebody()
    test_animals()
    test_outputs()
    test_downloader()
    test_unload_hook()
    test_cuda_fallback_cached()
    test_preview_busy()
    test_real_inference()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        sys.exit(1)
    print("all passed")
