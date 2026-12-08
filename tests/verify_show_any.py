#!/usr/bin/env python
"""
Checks for 🦇 Show Any / 🦇 Show Tensor Shape after the December 2026 pass.

A readout is a debugging aid, so the load-bearing claims are about it never
being the thing that breaks a queue or an old workflow:

1. **Nothing to show is a sentence, never an error.** No input, a ``None``,
   an empty string/list/dict each print something readable, and an unwired
   input is never requested (requesting it raises in the executor).
2. **The old ``enabled`` toggle is gone but old workflows keep working.**
   Saved graphs: a readout saved *off* loads bypassed, the stale slot is
   dropped and the ``value`` link moves to the right socket (web/bat_show.js).
   API prompts: a legacy ``enabled: false`` is read from the hidden PROMPT and
   still skips the upstream branch.
3. **The panel says why it is empty** (unwired / muted / bypassed source /
   empty subgraph input), flags a bypassed source that passed something on,
   labels list runs, and caps what it draws while Copy keeps the full text.
4. **Huge values are capped before they reach the browser.**

    python tests/verify_show_any.py          # JS checks need: pip install quickjs
"""

import importlib
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)

_failures = []


def check(label, cond, detail=""):
    if cond:
        print(f"  ok    {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        _failures.append(label)


def load_show():
    """Import bat_show without the pack __init__ (which needs a PromptServer)."""
    pkg = types.ModuleType("batpkg")
    pkg.__path__ = [PACK]
    sys.modules["batpkg"] = pkg
    if PACK not in sys.path:
        sys.path.insert(0, PACK)
    return importlib.import_module("batpkg.bat_show")


# ─── 1. backend: nothing to show ─────────────────────────────────────────────

def test_backend(bs):
    print("\nbackend: nothing to show is never an error")
    for cls in (bs.BatShowAny, bs.BatShowTensorShape):
        name = cls.__name__
        types_ = cls.INPUT_TYPES()
        check(f"{name}: no required inputs", types_["required"] == {})
        check(f"{name}: hidden PROMPT + UNIQUE_ID for legacy prompts",
              types_.get("hidden") == {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"})
        inst = cls()
        out = inst.show()
        check(f"{name}: unwired prints a sentence",
              out["ui"]["text"][0].startswith("nothing to show"))
        check(f"{name}: unwired is state 'absent'", out["ui"]["bat_show_state"] == ["absent"])
        check(f"{name}: unwired outputs None", out["result"][0] is None)
        check(f"{name}: never requests an unwired input",
              inst.check_lazy_status(prompt={}, unique_id="1") == [])
        check(f"{name}: requests a wired input",
              inst.check_lazy_status(prompt={}, unique_id="1", value=None) == ["value"])

    a = bs.BatShowAny()
    cases = {
        "None": (None, "None: the source node produced no value"),
        "empty string": ("", "(empty string)"),
        "empty list": ([], "(empty list)"),
        "empty tuple": ((), "(empty tuple)"),
        "empty dict": ({}, "(empty dict)"),
    }
    for label, (value, want) in cases.items():
        out = a.show(value)
        check(f"ShowAny {label} -> {want!r}", out["ui"]["text"][0] == want,
              f"got {out['ui']['text'][0]!r}")
        check(f"ShowAny {label} passes through", out["result"][0] is value)
        check(f"ShowAny {label} is state 'empty'", out["ui"]["bat_show_state"] == ["empty"])

    out = a.show(0)
    check("ShowAny 0 is a value, not empty", out["ui"]["text"][0] == "0"
          and out["ui"]["bat_show_state"] == ["value"])
    out = a.show(False)
    check("ShowAny False is a value, not empty", out["ui"]["text"][0] == "False")

    t = bs.BatShowTensorShape()
    out = t.show([])
    check("TensorShape empty list -> sentence, info mirrors it",
          out["result"][1] == "(empty list)")
    out = t.show()
    check("TensorShape unwired -> info is empty", out["result"] == (None, ""))

    try:
        import torch
    except ImportError:
        print("  skip  empty tensor (no torch)")
        return
    out = a.show({"samples": torch.zeros(1, 4, 8, 8), "downscale_ratio_spacial": 8})
    check("ShowAny summarises a tensor inside a dict (a LATENT)",
          "Tensor(1x4x8x8)" in out["ui"]["text"][0] and "[[[" not in out["ui"]["text"][0],
          out["ui"]["text"][0][:200])
    out = a.show(torch.zeros(0, 64, 64, 3))
    check("ShowAny empty batch names the shape",
          out["ui"]["text"][0] == "(empty tensor, shape [0, 64, 64, 3])",
          out["ui"]["text"][0])


# ─── 2. backend: legacy API prompts ──────────────────────────────────────────

def test_legacy_prompt(bs):
    print("\nbackend: legacy 'enabled' in API prompts")
    off = {"7": {"class_type": "Bat_ShowAny", "inputs": {"enabled": False, "value": ["3", 0]}}}
    on = {"7": {"class_type": "Bat_ShowAny", "inputs": {"enabled": True, "value": ["3", 0]}}}
    for cls in (bs.BatShowAny, bs.BatShowTensorShape):
        name = cls.__name__
        inst = cls()
        check(f"{name}: legacy off skips the upstream branch",
              inst.check_lazy_status(prompt=off, unique_id="7", value=None) == [])
        check(f"{name}: legacy on still requests it",
              inst.check_lazy_status(prompt=on, unique_id="7", value=None) == ["value"])
        out = inst.show(prompt=off, unique_id="7")
        check(f"{name}: legacy off says so and how to replace it",
              "Ctrl+B" in out["ui"]["text"][0] and out["ui"]["bat_show_state"] == ["off"])
        check(f"{name}: legacy off outputs None like before", out["result"][0] is None)
    out = bs.BatShowAny().show({"a": 1}, prompt=on, unique_id="7")
    check("legacy on shows the value", '"a": 1' in out["ui"]["text"][0])
    check("a broken PROMPT is not legacy-off",
          bs._legacy_off("not a dict", "7") is False and bs._legacy_off(None, None) is False)


# ─── 3. backend: size cap ────────────────────────────────────────────────────

def test_cap(bs):
    print("\nbackend: huge values are capped")
    big = "x" * (bs.MAX_TEXT + 12345)
    out = bs.BatShowAny().show(big)
    text = out["ui"]["text"][0]
    check("text sent to the browser is capped", len(text) < bs.MAX_TEXT + 100, len(text))
    check("the cap says how much was cut", "12,345 characters not sent" in text)
    check("passthrough is the full value", out["result"][0] is big)
    small = bs.BatShowAny().show("hello")
    check("short text is untouched", small["ui"]["text"][0] == "hello")


# ─── 4. frontend ─────────────────────────────────────────────────────────────

JS_PRELUDE = """
    var __els = [];
    var document = {createElement: function(tag){
        var e = {tag: tag, style:{}, textContent:"", scrollTop: 0, children: [],
                 appendChild: function(c){ this.children.push(c); },
                 addEventListener: function(){}};
        __els.push(e);
        return e;
    }};
    var console = {log:function(){}, warn:function(){}, error:function(){}};
    var setTimeout = function(f){ f(); };
    var __ext = null;
    var app = {registerExtension: function(o){ __ext = o; }};
    function addBatDOMWidget(node, name){ return {name: name}; }
    function refreshBatLayout(){}
    function clampNodeSize(node, w, h){ node._clamped = [w, h]; }

    // A stand-in for LGraphNode.prototype.configure: copies the saved fields.
    var base = {configure: function(info){
        this.mode = info.mode == null ? 0 : info.mode;
        this.inputs = info.inputs || [];
        this.widgets_values = info.widgets_values;
    },
    // As frontend 1.52 / 1.58 define it: the socket's link id, looked up in
    // the graph (and an error on a node outside a graph, like 1.58).
    getInputLink: function(slot){
        if (!this.graph) throw new Error("NullGraphError");
        var inp = this.inputs && this.inputs[slot];
        return inp && inp.link != null ? (this.graph.getLink(inp.link) || null) : null;
    }};
    function makeType(name) {
        var proto = Object.create(base);
        var t = {prototype: proto};
        __ext.beforeRegisterNodeDef(t, {name: name});
        return t;
    }
    // A graph whose links live in a Map (litegraph >= 1.49).
    function makeGraph(nodes, links) {
        var m = new Map();
        links.forEach(function(l){ m.set(l.id, l); });
        return {id: "g", links: m, inputs: [],
                getLink: function(id){ return m.get(id); },
                getNodeById: function(id){ return nodes[id] || null; }};
    }
    function make(t, id, graph, comfyClass) {
        var n = Object.create(t.prototype);
        n.id = -1; n.comfyClass = comfyClass;
        n.onNodeCreated();
        n.id = id; n.graph = graph;
        return n;
    }
    function panel(n) { return n._batShowEl.textContent; }
"""


def test_js():
    print("\nweb/bat_show.js")
    try:
        import quickjs
    except ImportError:
        print("  skip  (pip install quickjs)")
        return
    sys.path.insert(0, HERE)
    from _harness import auto_stub_js, strip_modules

    src = open(os.path.join(PACK, "web", "bat_show.js"), encoding="utf-8").read()
    lifecycle = open(os.path.join(PACK, "web", "bat_lifecycle.js"), encoding="utf-8").read()
    ctx = quickjs.Context()
    ctx.eval(auto_stub_js(src))
    ctx.eval(JS_PRELUDE)
    ctx.eval(strip_modules(lifecycle))
    ctx.eval(strip_modules(src))
    ctx.eval("var ShowAny = makeType('Bat_ShowAny'); var Calc = makeType('Bat_WanContextCalculator');")

    def js(expr):
        return ctx.eval(expr)

    # ── retro-compat of saved graphs ──
    print("  retro-compat")
    js("""
        var lnk = {id: 12, origin_id: 3, origin_slot: 0, target_id: 7, target_slot: 1};
        var g = makeGraph({}, [lnk]);
        var old = make(ShowAny, 7, g, 'Bat_ShowAny');
        old.configure({mode: 0, widgets_values: [false],
                       inputs: [{name: 'enabled', type: 'BOOLEAN', widget: {name: 'enabled'}, link: null},
                                {name: 'value', type: '*', link: 12}]});
    """)
    check("saved off -> loads bypassed", js("old.mode") == 4)
    check("stale 'enabled' socket dropped",
          js("JSON.stringify(old.inputs.map(function(i){return i.name}))") == '["value"]')
    check("value link re-pointed at socket 0", js("lnk.target_slot") == 0)
    check("stale widget value dropped", js("JSON.stringify(old.widgets_values)") == "[]")

    js("""
        var on = make(ShowAny, 8, makeGraph({}, []), 'Bat_ShowAny');
        on.configure({mode: 0, widgets_values: [true]});
        var muted = make(ShowAny, 9, makeGraph({}, []), 'Bat_ShowAny');
        muted.configure({mode: 2, widgets_values: [false]});
        var fresh = make(ShowAny, 10, makeGraph({}, []), 'Bat_ShowAny');
        var freshInfo = {mode: 0, widgets_values: [], inputs: [{name: 'value', type: '*', link: null}]};
        fresh.configure(freshInfo);
    """)
    check("saved on -> stays active", js("on.mode") == 0)
    check("saved off but muted -> stays muted", js("muted.mode") == 2)
    check("a new-format node is left alone",
          js("fresh.mode") == 0 and js("fresh.inputs.length") == 1)
    js("var calc = make(Calc, 11, makeGraph({}, []), 'Bat_WanContextCalculator');"
       "calc.configure({mode: 0, widgets_values: [false, 81]});")
    check("the context calculator's widgets are not touched",
          js("JSON.stringify(calc.widgets_values)") == "[false,81]")

    # ── why it is empty ──
    print("  reasons")
    absent = "{text: ['nothing to show: generic'], bat_show_state: ['absent']}"
    js(f"""
        var n1 = make(ShowAny, 20, makeGraph({{}}, []), 'Bat_ShowAny');
        n1.inputs = [{{name: 'value', link: null}}];
        n1.onExecuted({absent});

        var mutedSrc = {{id: 3, mode: 2, title: 'Load Image'}};
        var n2 = make(ShowAny, 21, makeGraph({{3: mutedSrc}}, [{{id: 5, origin_id: 3, origin_slot: 0, target_id: 21, target_slot: 0}}]), 'Bat_ShowAny');
        n2.inputs = [{{name: 'value', link: 5}}];
        n2.onExecuted({absent});

        var bypSrc = {{id: 4, mode: 4, title: 'VAE Decode'}};
        var g3 = makeGraph({{4: bypSrc}}, [{{id: 6, origin_id: 4, origin_slot: 0, target_id: 22, target_slot: 0}}]);
        var n3 = make(ShowAny, 22, g3, 'Bat_ShowAny');
        n3.inputs = [{{name: 'value', link: 6}}];
        n3.onExecuted({absent});

        var g4 = makeGraph({{}}, [{{id: 7, origin_id: -10, origin_slot: 0, target_id: 23, target_slot: 0}}]);
        g4.inputs = [{{name: 'images', label: 'plate'}}];
        var n4 = make(ShowAny, 23, g4, 'Bat_ShowAny');
        n4.inputs = [{{name: 'value', link: 7}}];
        n4.onExecuted({absent});

        var n5 = make(ShowAny, 24, g3, 'Bat_ShowAny');
        n5.inputs = [{{name: 'value', link: 6}}];
        n5.onExecuted({{text: ['{{"samples": "Tensor(1x4x8x8)"}}'], bat_show_state: ['value']}});
    """)
    check("unwired -> 'not connected'", "input is not connected" in js("panel(n1)"), js("panel(n1)"))
    check("muted source is named", 'node "Load Image" is muted' in js("panel(n2)"), js("panel(n2)"))
    check("bypassed source with nothing to pass is named",
          '"VAE Decode" is bypassed and has nothing' in js("panel(n3)"), js("panel(n3)"))
    check("empty subgraph input is named by its label",
          'subgraph input "plate"' in js("panel(n4)"), js("panel(n4)"))
    check("a bypassed source that passed something is flagged",
          js("panel(n5)").startswith('⚠ the source node "VAE Decode" is bypassed')
          and "samples" in js("panel(n5)"), js("panel(n5)"))

    # ── lists, cap, copy text ──
    print("  lists and cap")
    js("""
        var n6 = make(ShowAny, 30, makeGraph({}, []), 'Bat_ShowAny');
        n6.inputs = [{name: 'value', link: null}];
        n6.onExecuted({text: ['first', 'second'], bat_show_state: ['value', 'value']});
        var n7 = make(ShowAny, 31, makeGraph({}, []), 'Bat_ShowAny');
        var big = new Array(30001).join('y');
        n7.onExecuted({text: [big], bat_show_state: ['value']});
    """)
    check("list runs are labelled", js("panel(n6)") == "[0] first\n\n[1] second", repr(js("panel(n6)")))
    check("panel draws at most the display cap",
          js("panel(n7).length") < 20200 and "showing the first" in js("panel(n7)"))
    check("Copy keeps the full text", js("n7._batShowFull.length") == 30000)
    check("there is a Copy button",
          js("__els.some(function(e){ return e.tag === 'button' && e.textContent === 'Copy'; })"))

    # Layout (Baptiste, 7 Dec: the node opened ~180 px wide, Copy sat on the
    # text, the box ran past the node's bottom).
    print("  layout")
    check("a new node gets a sensible default size (a floor, before configure)",
          js("JSON.stringify(n7._clamped)") == "[400,220]", js("JSON.stringify(n7._clamped)"))
    check("Copy sits in a header row, not floating over the text",
          js("""(function(){ var b = __els.filter(function(e){ return e.tag === 'button'; }).pop();
                 return b.style.position !== 'absolute'; })()"""))
    check("the text box flexes inside the node (no height:100% overflow)",
          js("""(function(){ var p = n7._batShowEl;
                 return p.style.flex === '1 1 auto' && p.style.minHeight === '0' && !p.style.height; })()"""))

    js("calc.onExecuted({text: ['WAN sliding-context analysis']});")
    check("the context calculator's report is still shown as-is",
          js("panel(calc)") == "WAN sliding-context analysis")


def main():
    bs = load_show()
    test_backend(bs)
    test_legacy_prompt(bs)
    test_cap(bs)
    test_js()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED:")
        for f in _failures:
            print("  -", f)
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
