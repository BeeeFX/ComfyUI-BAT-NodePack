#!/usr/bin/env python
"""
🦇 Pose's JavaScript against its Python (quickjs, CPU, no weights).

1. `visibleWidgets()` (web/bat_pose.js) shows each model's own toggles and
   nothing else, and every Python widget is reachable.
2. The controlnet_aux migrations (web/bat-migrations.js) build arrays that line
   up with the node's widgets — same length, order and defaults as the Python
   — carry the old values over (enable/disable -> booleans, resolution, the
   xinsr stick -> line_scale), and every value is one the node accepts.
3. The wiring, with the real extension evaluated over stubbed ComfyUI/DOM: the
   viewer is mounted as a DOM widget with a fullscreen mount point and a
   settings panel, fullscreen shows the panel built from visibleWidgets() and
   edits the real widgets, a model change re-syncs visibility, a widget change
   posts every parameter to /bat/pose/render, and a run's ui message (token,
   thumbnail, "no animal found" note) reaches the viewer.

    pip install quickjs
    python tests/verify_pose_web.py
"""

import json
import os
import sys

try:
    import quickjs
except ImportError:
    print("SKIP  quickjs not installed (pip install quickjs)")
    sys.exit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import verify_pose as vp  # noqa: E402  (loads the pack modules)
from _harness import auto_stub_js, strip_modules  # noqa: E402

pose = vp.pose
FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILURES.append(name)


def grab(src, name):
    """One top-level `function name(...) {...}` out of an ES module."""
    start = src.index(f"function {name}(")
    depth, i = 0, src.index("{", start)
    while True:
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
        i += 1


pose_js = open(os.path.join(PACK, "web", "bat_pose.js"), encoding="utf-8").read()
mig_js = open(os.path.join(PACK, "web", "bat-migrations.js"), encoding="utf-8").read()

ctx = quickjs.Context()
ctx.eval("var WARNINGS = []; var console = {warn: function(m){WARNINGS.push(String(m));}, log: function(){}};")
ctx.eval(grab(pose_js, "visibleWidgets"))
ctx.eval("const caEnabled = (v) => v !== \"disable\" && v !== false;")
for fn in ("poseValues", "xinsrLineScale", "caResolution", "mapToPose"):
    ctx.eval(grab(mig_js, fn))


def js(expr, c=None):
    return json.loads((c or ctx).eval(f"JSON.stringify({expr})"))


SPEC = pose.BatPose.INPUT_TYPES()["required"]
WIDGETS = [n for n in SPEC if n != "image"]
MODELS = SPEC["model"][0]


# ---------------------------------------------------------------------------
# 1. Visibility
# ---------------------------------------------------------------------------

def test_visibility():
    always = {"model", "max_people", "confidence", "line_scale", "resolution",
              "match_input_size", "auto_download", "preview_frame"}
    expect = {"DWPose-L": {"detect_body", "detect_hands", "detect_face"},
              "RTMW-l*": {"detect_body", "detect_hands", "detect_face"},
              "Body only (RTMPose-x)": {"detect_body"},
              "Animal (RTMPose AP-10K)": set()}
    check("the table covers every model", set(expect) == set(MODELS))
    reachable = set()
    for m in MODELS:
        shown = set(js(f"visibleWidgets({json.dumps({'model': m, 'match_input_size': True})})"))
        reachable |= shown
        check(f"{m}: shows its own toggles only", shown == always | expect[m],
              f"extra {sorted(shown - always - expect[m])} missing {sorted(always | expect[m] - shown)}")
    off = set(js("visibleWidgets({model: 'DWPose-L', match_input_size: false})"))
    check("match_input_size off shows output_resolution", "output_resolution" in off)
    reachable |= off
    check("every widget is visible for some setting", reachable == set(WIDGETS), str(set(WIDGETS) - reachable))
    order = js("visibleWidgets({model: 'DWPose-L', match_input_size: false})")
    check("visible widgets keep the node's order", order == [w for w in WIDGETS if w in order], str(order))


# ---------------------------------------------------------------------------
# 2. Migrations
# ---------------------------------------------------------------------------

def as_params(arr):
    return dict(zip(WIDGETS, arr))


def test_migrations():
    d = js("poseValues({})")
    check("poseValues has one value per widget", len(d) == len(WIDGETS), f"{len(d)} vs {len(WIDGETS)}")
    py = pose._defaults()
    got = as_params(d)
    diffs = {k: (got[k], py[k]) for k in WIDGETS if got[k] != py[k] and k != "match_input_size"}
    check("migration defaults == the node's defaults (bar the output size)", not diffs, str(diffs))
    check("migrated nodes keep the processing size", got["match_input_size"] is False and got["output_resolution"] == 0)
    check("xinsrLineScale == bat_pose.xinsr_line_scale",
          all(js(f"xinsrLineScale({r})") == pose.xinsr_line_scale(r) for r in range(0, 9000, 64)))

    cases = [
        ("DWPreprocessor", ["enable", "enable", "enable", 512, "yolox_l.onnx", "dw-ll_ucoco_384.onnx", "disable"],
         dict(model="DWPose-L", detect_hands=True, detect_body=True, detect_face=True, resolution=512, line_scale=1.0), False),
        ("DWPreprocessor", ["disable", "enable", "disable", 1024, "yolox_l.onnx", "dw-ll_ucoco_384_bs5.torchscript.pt", "enable"],
         dict(model="DWPose-L", detect_hands=False, detect_body=True, detect_face=False, resolution=1024, line_scale=3.0), False),
        ("DWPreprocessor", ["enable", "disable", "enable", 768, "None", "dw-ll_ucoco_384.onnx", "enable"],
         dict(model="DWPose-L", detect_body=False, resolution=768, line_scale=2.0), True),
        ("DWPreprocessor", ["enable", "enable", "enable", 512],     # an older node: no stick widget
         dict(model="DWPose-L", resolution=512, line_scale=1.0), False),
        ("OpenposePreprocessor", ["enable", "enable", "disable", 640, "enable"],
         dict(model="DWPose-L", detect_hands=True, detect_face=False, resolution=640, line_scale=2.0), True),
        ("OpenposePreprocessor", ["disable", "enable", "enable", 32, "disable"],
         dict(model="DWPose-L", detect_hands=False, resolution=512, line_scale=1.0), True),
        ("AnimalPosePreprocessor", ["yolox_l.onnx", "rtmpose-m_ap10k_256.onnx", 768],
         dict(model="Animal (RTMPose AP-10K)", resolution=768, line_scale=1.0), False),
    ]
    for cls, old, want, warns in cases:
        ctx.eval("WARNINGS = []")
        arr = js(f"mapToPose({json.dumps(cls)}, {json.dumps(old)})")
        p = as_params(arr)
        bad = {k: (p.get(k), v) for k, v in want.items() if p.get(k) != v}
        check(f"{cls} {old} -> {want['model']}: values carried over", len(arr) == len(WIDGETS) and not bad, str(bad))
        accepted = pose.params_from_request(p)
        changed = {k: (p[k], accepted[k]) for k in WIDGETS if p[k] != accepted[k]}
        check(f"{cls}: every migrated value is one the node accepts", not changed, str(changed))
        warned = js("WARNINGS")
        check(f"{cls}: warns {'(model or detector changes)' if warns else 'nothing'}", bool(warned) == warns, str(warned))
    check("an unknown class is not mapped", js('mapToPose("CannyEdgePreprocessor", [1, 2])') is None)
    for name in ("DWPreprocessor", "OpenposePreprocessor", "AnimalPosePreprocessor"):
        check(f"{name} is registered as a migration to Bat_Pose", f'"{name}"' in mig_js)
    check("…via POSE_FROM, to Bat_Pose, re-wiring inputs by name",
          'to: "Bat_Pose"' in mig_js and "mapInputs: poseInputs" in mig_js and "...POSE_FROM.map" in mig_js)

    # The whole migrations file evaluates, and its setup() queues the three for
    # ETC_Core (registration waits for setup so installed node types can be
    # skipped; no LiteGraph here, so none are).
    m = quickjs.Context()
    m.eval("var console = {warn: function(){}, log: function(){}}; var window = {};"
           "var __ext = null; var app = {registerExtension: function (e) { __ext = e; }};")
    m.eval(strip_modules(mig_js))
    m.eval("__ext.setup();")
    queued = js("""window.ETC.pendingNodeMigrations.filter(function (x) { return x.to === "Bat_Pose"; })
                   .map(function (x) { return [x.from, x.mapWidgetValues(["enable", "enable", "enable", 640,
                        "yolox_l.onnx", "dw-ll_ucoco_384.onnx", "enable"])[7]]; })""", m)
    check("bat-migrations.js queues DW/Openpose/AnimalPose -> Bat_Pose, values mapped",
          sorted(q[0] for q in queued) == sorted(["DWPreprocessor", "OpenposePreprocessor", "AnimalPosePreprocessor"])
          and all(q[1] == 640 or q[0] == "AnimalPosePreprocessor" for q in queued), str(queued))

    # End to end: a migrated DWPreprocessor's values drive the node's drawing.
    arr = js('mapToPose("DWPreprocessor", ["disable", "enable", "disable", 512, "yolox_l.onnx", "dw-ll_ucoco_384.onnx", "enable"])')
    p = pose.params_from_request(as_params(arr))
    canvas, kp, _ = pose.render(vp.figure("wholebody"), p, pose.output_hw(p, 400, 300))
    person = kp["people"][0]
    check("migrated node: processing size, hands/face off, xinsr-thick sticks",
          canvas.shape[:2] == (400, 300) and person["hand_left_keypoints_2d"] == [0.0] * 63
          and person["face_keypoints_2d"] == [0.0] * 210 and len(person["pose_keypoints_2d"]) == 54
          and p["line_scale"] == 2.0)


# ---------------------------------------------------------------------------
# 3. Wiring (the real extension over stubs)
# ---------------------------------------------------------------------------

DOM = r"""
var console = {warn: function () {}, log: function () {}, error: function () {}};
function stubEl(tag) {
    var e = {
        tagName: String(tag).toUpperCase(), children: [], parentNode: null, dataset: {},
        textContent: "", value: "", checked: false, type: "", src: "", title: "",
        className: "", scrollTop: 0, _listeners: {},
        style: { cssText: "", display: "", setProperty: function () {} },
        appendChild: function (c) { c.parentNode = this; this.children.push(c); return c; },
        append: function () { for (var i = 0; i < arguments.length; i++) this.appendChild(arguments[i]); },
        replaceChildren: function () { this.children = []; this.append.apply(this, arguments); },
        addEventListener: function (t, fn) { (this._listeners[t] = this._listeners[t] || []).push(fn); },
        removeEventListener: function () {},
        setPointerCapture: function () {},
        getBoundingClientRect: function () { return {left: 0, top: 0, width: 100, height: 100}; },
    };
    return e;
}
var document = { createElement: function (t) { return stubEl(t); } };
var localStorage = { getItem: function () { return null; }, setItem: function () {} };
var URL = { createObjectURL: function () { return "blob:x"; }, revokeObjectURL: function () {} };
globalThis.__timers = [];
function setTimeout(fn) { globalThis.__timers.push(fn); return globalThis.__timers.length; }
function clearTimeout() {}
globalThis.flushTimers = function () {
    var t = globalThis.__timers; globalThis.__timers = [];
    t.forEach(function (fn) { fn(); });
};
"""

STUBS = r"""
globalThis.__toasts = [];
globalThis.__ext = null;
var app = {
    canvas: {},
    extensionManager: { toast: { add: function (t) { globalThis.__toasts.push(t); } } },
    registerExtension: function (e) { globalThis.__ext = e; },
};
globalThis.__posts = [];
var api = {
    fetchApi: function (url, opts) {
        globalThis.__posts.push({url: url, body: opts && opts.body ? JSON.parse(opts.body) : null});
        return Promise.resolve({
            status: 200, ok: true,
            headers: { get: function () { return JSON.stringify({exact: true, w: 30, h: 20, count: 0,
                                                               kind: "animal", note: "no animal found on frame 0"}); } },
            blob: function () { return Promise.resolve({}); },
            json: function () { return Promise.resolve({ok: false}); },
        });
    },
};
globalThis.__domWidgets = [];
function addBatDOMWidget(node, name, type, el, opts) {
    var w = {name: name, type: type, element: el, options: opts};
    globalThis.__domWidgets.push(w);
    return w;
}
globalThis.__fs = [];
function addBatFullscreen(node, widget, el, opts) { globalThis.__fs.push({node: node, widget: widget, el: el, opts: opts}); }
function batTrack(node) {
    return { dispose: function (fn) { return fn; }, timeout: function (t) { return t; },
             listener: function (el, t, fn) { el.addEventListener(t, fn); } };
}
function isNodeAlive(node) { return !!node; }
function batNodeCacheKey() { return "k"; }
function batCacheSet() {}
function batPreviewWillReplay() { return false; }
function batReplayLastExecution() {}
globalThis.__layouts = 0;
function refreshBatLayout() { globalThis.__layouts++; }
function clampNodeSize() {}
"""


def make_widgets():
    out = []
    for name in WIDGETS:
        kind, opts = SPEC[name][0], (SPEC[name][1] if len(SPEC[name]) > 1 else {})
        if isinstance(kind, list):
            w = {"name": name, "type": "combo", "value": opts.get("default", kind[0]),
                 "options": {"values": kind}}
        elif kind == "BOOLEAN":
            w = {"name": name, "type": "toggle", "value": opts["default"], "options": {}}
        else:
            w = {"name": name, "type": "number", "value": opts["default"],
                 "options": {k: opts[k] for k in ("min", "max") if k in opts}}
        out.append(w)
    return out


def test_wiring():
    c = quickjs.Context()
    c.eval(DOM)
    c.eval(auto_stub_js(pose_js))
    c.eval(STUBS)
    c.eval(strip_modules(pose_js))
    check("extension registered as Bat.Pose", js("globalThis.__ext && globalThis.__ext.name", c) == "Bat.Pose")
    c.eval(f"""
        var nodeType = {{ prototype: {{}} }};
        globalThis.__ext.beforeRegisterNodeDef(nodeType, {{ name: "Bat_Pose" }});
        var node = Object.create(nodeType.prototype);
        node.widgets = {json.dumps(make_widgets())};
        node.setDirtyCanvas = function () {{}};
        nodeType.prototype.onNodeCreated.call(node);
        globalThis.flushTimers();      // the deferred localStorage restore
        globalThis.W = function (n) {{ return node.widgets.find(function (w) {{ return w.name === n; }}); }};
    """)
    check("other node types are left alone",
          js("(function(){ var t = {prototype: {}}; globalThis.__ext.beforeRegisterNodeDef(t, {name: 'Bat_Lines'});"
             " return Object.keys(t.prototype).length; })()", c) == 0)
    check("the viewer is mounted as a DOM widget", js("globalThis.__domWidgets.length === 1 && "
                                                      "globalThis.__domWidgets[0].name === 'bat_pose_preview'", c))
    check("fullscreen wired to the same widget and element, with settings hooks",
          js("globalThis.__fs.length === 1 && globalThis.__fs[0].widget === globalThis.__domWidgets[0] && "
             "globalThis.__fs[0].el === globalThis.__domWidgets[0].element && "
             "typeof globalThis.__fs[0].opts.onEnter === 'function' && typeof globalThis.__fs[0].opts.onExit === 'function'", c))
    check("the picture area is the fullscreen mount (data-bat-fs-mount)",
          js("""(function(){ var stack = [globalThis.__domWidgets[0].element], n = 0;
                 while (stack.length) { var e = stack.shift(); if (e.dataset.batFsMount === "1") n++;
                   stack = stack.concat(e.children); } return n; })()""", c) == 1)
    hidden = js("node.widgets.filter(function (w) { return w.hidden; }).map(function (w) { return w.name; })", c)
    check("DWPose-L: output_resolution hidden, the toggles shown", hidden == ["output_resolution"], str(hidden))

    c.eval("W('model').value = 'Animal (RTMPose AP-10K)'; W('model').callback('Animal (RTMPose AP-10K)');")
    hidden = js("node.widgets.filter(function (w) { return w.hidden; }).map(function (w) { return w.name; })", c)
    check("model -> Animal hides all three toggles",
          set(hidden) == {"detect_body", "detect_hands", "detect_face", "output_resolution"}, str(hidden))

    c.eval("globalThis.__fs[0].opts.onEnter();")
    rows = js("""(function(){ var el = node._batPoseSettings.el, out = [];
                 el.children.forEach(function (r) { if (r.tagName === 'LABEL') out.push(r.children[0].textContent); });
                 return {display: el.style.display, rows: out}; })()""", c)
    want = [w.replace("_", " ") for w in js("visibleWidgets({model: 'Animal (RTMPose AP-10K)', match_input_size: true})")]
    check("fullscreen: settings panel shown, one row per visible widget", rows["display"] == "" and rows["rows"] == want,
          str(rows))
    c.eval("""(function(){ var el = node._batPoseSettings.el;
                var row = el.children.filter(function (r) { return r.tagName === 'LABEL'; })[0];
                var sel = row.children[1]; sel.value = 'DWPose-L'; sel.onchange(); })()""")
    check("a panel edit sets the real widget and runs its callback (toggles come back)",
          js("W('model').value", c) == "DWPose-L" and not js("W('detect_hands').hidden", c))
    rows = js("""node._batPoseSettings.el.children.filter(function (r) { return r.tagName === 'LABEL'; }).length""", c)
    check("…and the panel rebuilds with the new model's rows", rows == len(js("visibleWidgets({model: 'DWPose-L', match_input_size: true})")))
    c.eval("globalThis.__fs[0].opts.onExit();")
    check("leaving fullscreen hides the panel", js("node._batPoseSettings.el.style.display", c) == "none")

    c.eval("""nodeType.prototype.onExecuted.call(node, {token: ['tok1'], frames: [3], preview_frame: [0],
             thumb: ['AAA'], source: ['BBB'], note: ['no animal found on frame 0']});""")
    check("a run's note is toasted", js("globalThis.__toasts.length === 1 && globalThis.__toasts[0].detail", c)
          == "no animal found on frame 0")
    c.eval("W('line_scale').value = 2.5; W('line_scale').callback(2.5); globalThis.flushTimers();")
    while c.execute_pending_job():
        pass
    posts = js("globalThis.__posts.filter(function (p) { return p.url === '/bat/pose/render'; })", c)
    body = posts[-1]["body"] if posts else {}
    check("a widget change posts the cached token and every parameter to /bat/pose/render",
          bool(posts) and body.get("token") == "tok1" and body.get("line_scale") == 2.5
          and set(WIDGETS) <= set(body) | {"preview_frame"} and set(WIDGETS) - {"preview_frame"} <= set(body),
          str(body))
    status = js("""(function(){ var bar = globalThis.__domWidgets[0].element.children[0];
                    return bar.children[bar.children.length - 1].textContent; })()""", c)
    check("the render's note shows in the status bar", "no animal found on frame 0" in status, status)


if __name__ == "__main__":
    test_visibility()
    test_migrations()
    test_wiring()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        sys.exit(1)
    print("all passed")
