#!/usr/bin/env python
"""
Behavioural checks for the ten utility nodes added on 2026-09-17.

These exist so ``ComfyUI-Easy-Use`` and ``comfyui-art-venture`` can be removed
from the studio installs. That makes the migration path, not the nodes, the
risky part: a workflow someone opens next month gets rewritten in place by
ETC_Core's popup, and a wrong widget index or output slot silently changes
what that workflow computes. Six claims are load-bearing enough to test:

1. **Migration is lossless for `easy compare`.** Its operator list is a widget
   value that carries straight across. If BAT's list is missing an entry the
   migrated node comes back set to something the artist never chose — and
   four of easy-use's ten operators ("a > 0" and friends) are ones no sane
   person would design in today. They are kept for exactly this reason.

2. **`Bat_IndexSwitch` has as many branches as were reachable before.**
   easy-use built 20 input slots and clamped its index widget to 0-9. Ten is
   therefore the real number, and fewer would drop live links.

3. **`StringToInt` lands on the INT output.** Core's `ComfyNumberConvert`
   emits FLOAT on slot 0 and INT on slot 1. Migrating without moving the
   output link turns every frame count in the graph into a float.

4. **The display nodes never request an input that is not there.** Asking
   for an unwired lazy input makes the executor raise and fails the whole
   queue. (Their old `enabled` toggle is gone; tests/verify_show_any.py covers
   the replacement and its retro-compat.)

5. **Passthrough is identity.** These nodes get inserted mid-wire. Returning a
   copy, or a rendering, instead of the object itself would be an invisible
   change to whatever is downstream.

6. **`Bat_ListIndex` keeps the batch dimension.** `t[i]` drops it and the
   result stops being a valid IMAGE; `t[i:i+1]` does not.

    pip install quickjs
    python tests/verify_utility_nodes.py
"""

import importlib
import os
import re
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


def load_pack_modules():
    """Import the new modules without the pack __init__.

    __init__ pulls in bat_video_loader, which registers aiohttp routes at
    import time and therefore needs a live PromptServer. Nothing here does.
    """
    pkg = types.ModuleType("batpkg")
    pkg.__path__ = [PACK]
    sys.modules["batpkg"] = pkg
    if PACK not in sys.path:
        sys.path.insert(0, PACK)
    return (importlib.import_module("batpkg.bat_convert"),
            importlib.import_module("batpkg.bat_logic"),
            importlib.import_module("batpkg.bat_show"))


# ─── 1. registration ─────────────────────────────────────────────────────────

NEW_NODES = [
    "Bat_ShowAny", "Bat_ShowTensorShape", "Bat_ConvertAny", "Bat_AnyToString",
    "Bat_NumberToString", "Bat_Compare", "Bat_IndexSwitch", "Bat_ListLength",
    "Bat_ListIndex", "Bat_ListBatch",
]


def test_registration():
    print("\nregistration")
    src = open(os.path.join(PACK, "__init__.py"), encoding="utf-8").read()
    classes = set(re.findall(r'"(Bat_[A-Za-z0-9_]+)":\s+[A-Z]', src))
    names = set(re.findall(r'"(Bat_[A-Za-z0-9_]+)":\s+"', src))
    for n in NEW_NODES:
        check(f"{n} in NODE_CLASS_MAPPINGS", n in classes)
        check(f"{n} has a display name", n in names)
    check("no node without a display name", not (classes - names),
          str(sorted(classes - names)))


# ─── 2. conversion ───────────────────────────────────────────────────────────

def test_convert(bc):
    print("\nconversion")
    c = bc.BatConvertAny()
    check("'3.7' -> int truncates", c.convert("3.7", "int") == (3,))
    check("'3.7' -> float parses", c.convert("3.7", "float") == (3.7,))
    # bool("False") is True in Python; the whole point of the falsey table.
    check("'false' -> boolean is False", c.convert("false", "boolean") == (False,))
    check("'0' -> boolean is False", c.convert("0", "boolean") == (False,))
    check("'yes' -> boolean is True", c.convert("yes", "boolean") == (True,))
    check("ConvertAny is not an OUTPUT_NODE",
          getattr(bc.BatConvertAny, "OUTPUT_NODE", False) is False,
          "an output node is an unconditional execution root")

    n = bc.BatNumberToString()
    check("42 pad4 -> '0042'", n.to_string(42, -1, 4) == ("0042",))
    check("3 pad3 prefix v -> 'v003'", n.to_string(3, -1, 3, "v") == ("v003",))
    check("3.14159 dec2 -> '3.14'", n.to_string(3.14159, 2, 0) == ("3.14",))
    check("-7 pad4 keeps sign -> '-0007'", n.to_string(-7, -1, 4) == ("-0007",))
    check("2.5 dec1 pad4 pads whole part only",
          n.to_string(2.5, 1, 4) == ("0002.5",))
    check("int stays int-shaped", n.to_string(5, -1, 0) == ("5",))
    # Past 2**53 a float cannot hold every integer; seeds live up there.
    check("a 64-bit seed keeps every digit",
          n.to_string(123456789012345678, -1, 0) == ("123456789012345678",),
          str(n.to_string(123456789012345678, -1, 0)))
    check("2**63-1 keeps every digit",
          n.to_string(2 ** 63 - 1, -1, 0) == (str(2 ** 63 - 1),))
    check("an int string keeps every digit",
          n.to_string("18446744073709551615", -1, 0) == ("18446744073709551615",))
    check("int with decimals -> '42.00'", n.to_string(42, 2, 0) == ("42.00",))
    check("bool still formats as 1", n.to_string(True, -1, 0) == ("1",))


# ─── 3. logic ────────────────────────────────────────────────────────────────

# Verbatim from comfyui-easy-use py/nodes/logic.py COMPARE_FUNCTIONS.
EASY_OPS = ["a == b", "a != b", "a < b", "a > b", "a <= b", "a >= b",
            "a > 0", "a <= 0", "b > 0", "b <= 0"]


def test_logic(bl):
    print("\nlogic")
    missing = [o for o in EASY_OPS if o not in bl.COMPARE_OPS]
    check("every easy-use compare operator survives migration",
          not missing, f"missing {missing}")

    c = bl.BatCompare()
    check("5 > 3", c.compare(5, 3, "a > b") == (True,))
    check("a > 0 ignores b", c.compare(5, None, "a > 0") == (True,))
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        x = torch.zeros(2, 4, 4, 3)
        check("two equal IMAGEs compare equal",
              c.compare(x, x.clone(), "a == b") == (True,))
        check("different values are not equal",
              c.compare(x, x + 1, "a == b") == (False,))
        check("different shapes are not equal (no broadcast error)",
              c.compare(x, x[:1], "a != b") == (True,))
        try:
            c.compare(x, None, "a > 0")
            check("ordering a batch raises", False, "no error raised")
        except TypeError as e:
            check("ordering a batch raises a readable TypeError",
                  "truth value" in str(e), str(e))

    check("Bat_IndexSwitch exposes 10 branches", bl.MAX_BRANCHES == 10,
          "easy-use's index widget allowed 0-9")
    s = bl.BatIndexSwitch()
    opt = bl.BatIndexSwitch.INPUT_TYPES()["optional"]
    check("every branch input is lazy",
          all(v[1].get("lazy") for v in opt.values()),
          "without lazy, all branches execute and all but one are discarded")
    # A wired-but-unevaluated input arrives as None; an unwired one is absent.
    check("only the selected branch is requested",
          s.check_lazy_status(index=3, value0=None, value3=None) == ["value3"])
    check("an unwired selected branch is NOT requested",
          s.check_lazy_status(index=3, value0=None) == [],
          "the executor raises NodeInputError for an input with no link")
    check("an evaluated branch is not requested again",
          s.check_lazy_status(index=3, value3="x") == [])
    check("branch 9 is selectable", s.switch(index=9, value9="nine") == ("nine",))
    try:
        s.switch(index=2, value0="zero")
        check("unwired branch raises", False, "no error raised")
    except ValueError as e:
        check("unwired branch names the input", "value2" in str(e)
              and "out of range" not in str(e), str(e))
    try:
        s.switch(index=2, value2=None)
        check("a None branch raises", False, "no error raised")
    except ValueError as e:
        check("a None branch names the input", "value2" in str(e))


def test_lists(bl):
    print("\nlists")
    L, I, B = bl.BatListLength(), bl.BatListIndex(), bl.BatListBatch()
    check("length of a list", L.length([1, 2, 3]) == (3,))
    check("length of None is 0", L.length(None) == (0,))
    check("negative index", I.pick([10, 20, 30], -1) == (30,))
    try:
        I.pick([1, 2], 9)
        check("out-of-range index raises", False)
    except IndexError as e:
        check("out-of-range index explains itself", "out of range" in str(e))
    check("join lists", B.join([1, 2], [3]) == ([1, 2, 3],))
    check("join passes through a missing side", B.join(None, [9]) == ([9],))

    # The executor hands an INPUT_IS_LIST node the whole ComfyUI list at once
    # (and a plain output as a list of one).
    LL = bl.BatListLengthList
    check("List Length (list) takes the whole list", LL.INPUT_IS_LIST is True)
    check("15 tiles count as 15", LL().length(["tile"] * 15) == (15,))
    check("a single batch counts as 1", LL().length([[1, 2, 3]]) == (1,))

    try:
        import torch
    except ImportError:
        print("  skip  tensor checks (no torch)")
        return
    batch = torch.rand(10, 64, 64, 3)
    out = I.pick(batch, -1)[0]
    check("ListIndex keeps the batch dimension", tuple(out.shape) == (1, 64, 64, 3),
          f"got {tuple(out.shape)} — t[i] would give (64, 64, 3)")
    check("ListLength of a batch is its frame count", L.length(batch) == (10,))
    try:
        sc = I.pick(torch.tensor(3.5), 0)[0]
        check("ListIndex on a 0-dim tensor returns it (a batch of one)",
              sc.dim() == 0 and float(sc) == 3.5)
    except Exception as e:
        check("ListIndex on a 0-dim tensor returns it (a batch of one)", False, repr(e))
    joined = B.join(torch.rand(3, 64, 64, 3), torch.rand(2, 64, 64, 3))[0]
    check("join concatenates along frames", tuple(joined.shape) == (5, 64, 64, 3))
    try:
        B.join(torch.rand(3, 64, 64, 3), torch.rand(2, 32, 32, 3))
        check("mismatched batches raise", False)
    except ValueError as e:
        check("mismatched batches say which shapes", "64" in str(e) and "32" in str(e))


# ─── 4. display nodes ────────────────────────────────────────────────────────

def test_show(bs):
    print("\ndisplay nodes")
    for cls in (bs.BatShowAny, bs.BatShowTensorShape):
        name = cls.__name__
        check(f"{name} is an OUTPUT_NODE", cls.OUTPUT_NODE is True,
              "a dead-end readout never executes otherwise")
        inst = cls()
        check(f"{name} wired -> requests its input",
              inst.check_lazy_status(value=None) == ["value"])
        check(f"{name} unwired -> requests nothing",
              inst.check_lazy_status() == [],
              "requesting an unwired input fails the whole prompt")
        check(f"{name} has no enabled toggle any more",
              "enabled" not in cls.INPUT_TYPES()["required"])
        opt = cls.INPUT_TYPES()["optional"]["value"][1]
        check(f"{name} value input is lazy", opt.get("lazy") is True)

    a = bs.BatShowAny()
    sentinel = {"frames": 48}
    out = a.show(sentinel)
    check("ShowAny passes the same object through",
          out["result"][0] is sentinel, "a copy would be an invisible change")
    check("ShowAny renders text", "48" in out["ui"]["text"][0])
    none = a.show()
    check("ShowAny with no input says so", "nothing to show" in none["ui"]["text"][0])
    check("ShowAny outputs None with no input", none["result"] == (None,))

    t = bs.BatShowTensorShape()
    try:
        import torch
    except ImportError:
        print("  skip  tensor report (no torch)")
        return
    x = torch.rand(48, 1080, 1920, 3)
    r = t.show(x)
    text = r["ui"]["text"][0]
    check("ShowTensorShape passes the tensor through", r["result"][0] is x)
    check("report names the shape", "[48, 1080, 1920, 3]" in text)
    check("report labels the layout", "1920x1080" in text and "3 ch" in text)
    check("report gives dtype and device", "float32" in text and "cpu" in text)
    check("report gives memory size", "MiB" in text)
    check("info output mirrors the panel", r["result"][1] == text)


# ─── 5. migrations ───────────────────────────────────────────────────────────

EXPECTED_MIGRATIONS = {
    "easy showAnything": "Bat_ShowAny",
    "easy showTensorShape": "Bat_ShowTensorShape",
    "easy convertAnything": "Bat_ConvertAny",
    "easy compare": "Bat_Compare",
    "easy lengthAnything": "Bat_ListLength",
    "easy indexAnything": "Bat_ListIndex",
    "easy batchAnything": "Bat_ListBatch",
    "easy anythingIndexSwitch": "Bat_IndexSwitch",
    "StringToInt": "ComfyNumberConvert",
    "StringToNumber": "ComfyNumberConvert",
    "BooleanPrimitive": "PrimitiveBoolean",
    "easy string": "PrimitiveString",
    "easy boolean": "PrimitiveBoolean",
    "easy int": "PrimitiveInt",
    "easy float": "PrimitiveFloat",
    "Qwen2.5VL": "AILab_QwenVL_Advanced",
}


def test_migrations():
    print("\nmigrations")
    try:
        import quickjs
    except ImportError:
        print("  skip  (pip install quickjs)")
        return

    ctx = quickjs.Context()
    ctx.eval("""
        var __got = {};
        var console = {log:function(){}, warn:function(){}};
        var window = {ETC:{registerNodeMigration:function(m){ __got[m.from] = m; }}};
        var queueMicrotask = function(f){ f(); };
        var setTimeout = function(){};
    """)
    _eval_migrations(ctx)

    for legacy, target in EXPECTED_MIGRATIONS.items():
        got = ctx.eval(f"__got[{legacy!r}] ? __got[{legacy!r}].to : null")
        check(f"{legacy} -> {target}", got == target, f"got {got!r}")

    # The one that silently corrupts a graph if it regresses.
    slot = ctx.eval("__got['StringToInt'].mapOutputs ? "
                    "__got['StringToInt'].mapOutputs(0) : -1")
    check("StringToInt output moves to the INT slot", slot == 1,
          "ComfyNumberConvert emits FLOAT on 0, INT on 1")

    seeded = ctx.eval("JSON.stringify(__got['easy showAnything'].mapWidgetValues([]))")
    check("showAnything migrates with no widget values", seeded == "[]",
          "the readouts have no widgets since the enabled toggle went")

    # BAT targets must actually be registered, or the popup offers a
    # replacement that cannot be placed.
    init = open(os.path.join(PACK, "__init__.py"), encoding="utf-8").read()
    registered = set(re.findall(r'"(Bat_[A-Za-z0-9_]+)":\s+[A-Z]', init))
    for legacy, target in EXPECTED_MIGRATIONS.items():
        if target.startswith("Bat_"):
            check(f"target {target} is registered", target in registered)


# ─── 6. the front-end panel ──────────────────────────────────────────────────

def test_show_js():
    print("\nweb/bat_show.js")
    try:
        import quickjs
    except ImportError:
        print("  skip  (pip install quickjs)")
        return
    sys.path.insert(0, HERE)
    from _harness import auto_stub_js, strip_modules

    src = open(os.path.join(PACK, "web", "bat_show.js"), encoding="utf-8").read()
    # The undo replay lives in bat_lifecycle.js; load the real one so the test
    # exercises it rather than a stub.
    lifecycle = open(os.path.join(PACK, "web", "bat_lifecycle.js"),
                     encoding="utf-8").read()
    ctx = quickjs.Context()
    ctx.eval(auto_stub_js(src))
    ctx.eval("""
        var __el = null;
        var document = {createElement: function(tag){
            var e = {style:{}, textContent:"", scrollTop: 0, children: [],
                     appendChild: function(c){ this.children.push(c); },
                     addEventListener: function(){}};
            if (tag === "pre") __el = e;   // the text panel, not the Copy button
            return e;
        }};
        var console = {log:function(){}, warn:function(){}, error:function(){}};
        var setTimeout = function(f){ f(); };
        var __ext = null;
        var app = {registerExtension: function(o){ __ext = o; }};
        function addBatDOMWidget(node, name){ return {name: name}; }
        function refreshBatLayout(){}
    """)
    ctx.eval(strip_modules(lifecycle))
    ctx.eval(strip_modules(src))

    check("extension registers", ctx.eval("__ext && __ext.name") == "BAT.ShowNodes")

    # Mirrors LiteGraph: createNode() runs onNodeCreated while the id is still
    # -1; LGraph.configure() assigns the real id afterwards, then fires
    # onAfterGraphConfigured. The old replay looked the id up in
    # onNodeCreated and so never hit.
    ctx.eval("""
        var proto = {};
        var nodeType = {prototype: proto};
        __ext.beforeRegisterNodeDef(nodeType, {name: "Bat_ShowAny"});
        var graph = {id: "g1"};
        function make(id, g) {
            var n = Object.create(proto);
            n.id = -1;
            n.onNodeCreated();
            n.id = id; n.graph = g;
            n.onAfterGraphConfigured && n.onAfterGraphConfigured();
            return n;
        }
        var node = make(7, graph);
    """)
    check("panel starts with a placeholder",
          "not run" in ctx.eval("__el.textContent"))

    ctx.eval("node.onExecuted({text: ['shape [48, 1080, 1920, 3]']})")
    check("panel shows the payload", "1920" in ctx.eval("__el.textContent"))

    # Undo is a full loadGraphData: the node object is thrown away and rebuilt.
    ctx.eval("var node2 = make(7, graph);")
    check("payload survives an undo rebuild",
          "1920" in ctx.eval("__el.textContent"),
          "a rebuilt node with the same id must replay its last text")

    ctx.eval("var other = make(99, graph);")
    check("an unrelated node does not inherit it",
          "not run" in ctx.eval("__el.textContent"))

    ctx.eval("var elsewhere = make(7, {id: 'g2'});")
    check("the same id in another workflow does not inherit it",
          "not run" in ctx.eval("__el.textContent"))

    ctx.eval("""
        var calcType = {prototype: {}};
        __ext.beforeRegisterNodeDef(calcType, {name: "Bat_WanContextCalculator"});
        var calc = Object.create(calcType.prototype);
        calc.id = -1; calc.onNodeCreated();
        calc.onExecuted({text: ['WAN sliding-context analysis']});
    """)
    check("the context calculator's report is shown too",
          "sliding-context" in ctx.eval("__el.textContent"))


def test_vace_js():
    print("\nweb/bat_vace.js")
    try:
        import quickjs
    except ImportError:
        print("  skip  (pip install quickjs)")
        return
    sys.path.insert(0, HERE)
    from _harness import auto_stub_js, strip_modules

    src = open(os.path.join(PACK, "web", "bat_vace.js"), encoding="utf-8").read()
    ctx = quickjs.Context()
    ctx.eval(auto_stub_js(src))
    # `__store` stands in for the frontend's widget value store: Nodes 2.0
    # renders rows in ITS order (append on add, drop only via removeWidget),
    # and a same-named re-add re-binds to a surviving entry's value.
    ctx.eval("""
        var console = {log:function(){}, warn:function(){}, error:function(){}};
        var __ext = null;
        var app = {registerExtension: function(o){ __ext = o; }};
        var __store = [];
        var __values = {};
        function makeNode() {
            var n = Object.create(__proto);
            n.widgets = []; n.inputs = []; n.properties = {};
            n.addWidget = function(type, name, value, cb) {
                var w = {type: type, name: name, callback: cb};
                w.value = (name in __values) ? __values[name] : value;
                __values[name] = w.value;
                this.widgets.push(w); __store.push(name); return w;
            };
            n.removeWidget = function(w) {
                this.widgets.splice(this.widgets.indexOf(w), 1);
                __store.splice(__store.indexOf(w.name), 1);
                delete __values[w.name];
            };
            n.addInput = function(name){ this.inputs.push({name: name}); };
            n.findInputSlot = function(name){
                for (var i = 0; i < this.inputs.length; i++)
                    if (this.inputs[i].name === name) return i;
                return -1;
            };
            n.removeInput = function(i){ this.inputs.splice(i, 1); };
            n.computeSize = function(){ return [1, 1]; };
            n.setSize = function(){}; n.setDirtyCanvas = function(){};
            return n;
        }
        function names(list) { return JSON.stringify(list); }
    """)
    ctx.eval(strip_modules(src))
    ctx.eval("""
        var __proto = {};
        __ext.beforeRegisterNodeDef({prototype: __proto}, {name: "Bat_VaceBatchTool"});
        var node = makeNode();
        node.onNodeCreated();
        function click(label) {
            for (var i = 0; i < node.widgets.length; i++)
                if (node.widgets[i].name === label) return node.widgets[i].callback();
        }
        click("+ Keyframe"); click("+ Keyframe");
    """)
    want = '["index_1","index_2","+ Keyframe","\u2212 Keyframe"]'
    check("canvas order: index rows above the buttons",
          ctx.eval("names(node.widgets.map(function(w){return w.name;}))") == want,
          ctx.eval("names(node.widgets.map(function(w){return w.name;}))"))
    check("store (Nodes 2.0) order: index rows above the buttons",
          ctx.eval("names(__store)") == want, ctx.eval("names(__store)"))
    ctx.eval("""
        node.widgets[1].value = 40; __values["index_2"] = 40;
        click("\u2212 Keyframe"); click("+ Keyframe");
    """)
    check("a removed row leaves no store entry behind, so re-adding starts at 0",
          ctx.eval("node.widgets[1].value") == 0,
          f"got {ctx.eval('node.widgets[1].value')}")
    check("inputs follow the rows",
          ctx.eval("names(node.inputs.map(function(i){return i.name;}))")
          == '["image_1","mask_1","image_2","mask_2"]')


def _find_qwen_config():
    """ComfyUI-QwenVL's config.json, if that pack sits beside this one.

    The two packs are deployed independently, so this check is best-effort:
    it upgrades the assertion where the data is available rather than failing
    on an install that simply does not carry the pack.
    """
    import json as _json
    custom_nodes = os.path.dirname(PACK)
    candidate = os.path.join(custom_nodes, "ComfyUI-QwenVL", "config.json")
    if not os.path.isfile(candidate):
        return None
    try:
        with open(candidate, encoding="utf-8") as fh:
            return _json.load(fh)
    except Exception:
        return None


# ─── 7. the QwenVL consolidation ─────────────────────────────────────────────

def _eval_migrations(ctx, registered=None):
    """Evaluate web/bat-migrations.js in `ctx` and run its setup() hook.

    The file is an ES module (it imports `app` to register at setup time, after
    the node types exist), so the import is stripped and `app` stubbed.
    `registered`: the node types LiteGraph knows here, or None for no LiteGraph.
    """
    import json as _json
    src = open(os.path.join(PACK, "web", "bat-migrations.js"), encoding="utf-8").read()
    src = re.sub(r"^import .*?;\s*$", "", src, flags=re.M)
    ctx.eval("var __ext = null; var app = {registerExtension: function(e){ __ext = e; }};")
    if registered is not None:
        reg = {k: {} for k in registered}
        ctx.eval(f"globalThis.LiteGraph = {{registered_node_types: {_json.dumps(reg)}}};")
    ctx.eval(src)
    ctx.eval("__ext.setup();")


def test_migrations_skip_installed():
    """A migration whose legacy node is installed is not registered.

    ETC_Core's engine offers every registered migration it finds, working node
    or not: with comfyui_controlnet_aux installed beside BAT, every workflow
    using Canny or DWPose asked to "replace" them on every open.
    """
    print("\nmigrations skip installed node types")
    try:
        import quickjs
    except ImportError:
        print("  skip  (pip install quickjs)")
        return
    prelude = """
        var __got = {}; var __log = [];
        var console = {log:function(m){ __log.push(String(m)); }, warn:function(){}};
        var window = {ETC:{registerNodeMigration:function(m){ __got[m.from] = m; }}};
    """
    installed = ["CannyEdgePreprocessor", "DWPreprocessor", "AIO_Preprocessor", "Volt_VideoGridSplit",
                 "Bat_Lines", "Bat_Pose"]
    ctx = quickjs.Context()
    ctx.eval(prelude)
    _eval_migrations(ctx, registered=installed)
    for t in installed[:4]:
        check(f"{t} installed -> not registered", ctx.eval(f"!__got[{t!r}]"))
    for t in ["HEDPreprocessor", "OpenposePreprocessor", "Volt_WanBatchFormat", "easy showAnything"]:
        check(f"{t} not installed -> registered", ctx.eval(f"!!__got[{t!r}]"))
    check("the skip is logged with the names",
          ctx.eval("__log.some(function(l){ return /4 not registered/.test(l) && /CannyEdgePreprocessor/.test(l); })"))

    ctx = quickjs.Context()
    ctx.eval(prelude)
    _eval_migrations(ctx, registered=None)
    check("no LiteGraph to ask -> everything registered (old behaviour)",
          ctx.eval("!!__got['CannyEdgePreprocessor'] && !!__got['Volt_VideoGridSplit']"))

    ctx = quickjs.Context()
    ctx.eval(prelude.replace("var window = {ETC:{registerNodeMigration:function(m){ __got[m.from] = m; }}};",
                             "var window = {};"))
    _eval_migrations(ctx, registered=installed)
    check("ETC registry not up yet -> queued, still without the installed ones",
          ctx.eval("window.ETC.pendingNodeMigrations.length > 0 && "
                   "!window.ETC.pendingNodeMigrations.some(function(m){ return m.from === 'CannyEdgePreprocessor'; })"))


def test_qwen_migration():
    """alexcong Qwen2.5VL -> 1038lab AILab_QwenVL_Advanced.

    Nine widgets become sixteen in a different order, so everything here is a
    hand-written map and every entry is a chance to put a value in the wrong
    slot. The input map matters even more: a workflow that converted `seed` to
    an input puts it at slot 1, which is where the target's `video` socket
    lives — a positional map would wire a seed into the video input and nobody
    would notice until the captions came back wrong.
    """
    print("\nQwenVL consolidation")
    try:
        import quickjs
    except ImportError:
        print("  skip  (pip install quickjs)")
        return

    ctx = quickjs.Context()
    ctx.eval("""
        var __got = {}; var __warn = [];
        var console = {log:function(){}, warn:function(m){ __warn.push(String(m)); }};
        var window = {ETC:{registerNodeMigration:function(m){ __got[m.from] = m; }}};
        var queueMicrotask = function(f){ f(); };
        var setTimeout = function(){};
    """)
    _eval_migrations(ctx)

    import json as _json

    # The exact widgets_values from the two studio workflows.
    studio = ["PROMPT TEXT", "Qwen2.5-VL-3B-Instruct", "none", False,
              0.7, 1024, 1, "fixed", ""]
    ctx.eval(f"var __o = {_json.dumps(studio)};")
    out = _json.loads(ctx.eval("JSON.stringify(__got['Qwen2.5VL'].mapWidgetValues(__o))"))

    check("widget count matches the target node", len(out) == 16, f"got {len(out)}")
    check("prompt lands in custom_prompt (index 6)", out[6] == "PROMPT TEXT",
          "custom_prompt overrides preset_prompt in AILab_QwenVL.py:368-370")
    check("model carries over", out[0] == "Qwen2.5-VL-3B-Instruct")
    check("quantization 'none' -> 'None (FP16)'", out[1] == "None (FP16)")
    check("max_new_tokens -> max_tokens (index 7)", out[7] == 1024)
    check("temperature preserved (index 8)", out[8] == 0.7)
    check("keep_model_loaded preserved (index 13)", out[13] is False)
    # preset_prompt is inert once custom_prompt is set, but it still has to be a
    # value the combo accepts or the node fails validation. Check it against the
    # pack's real prompt list where that pack is installed alongside this one —
    # a hand-typed emoji literal is exactly the kind of thing that drifts (the
    # first version of this test lost the U+FE0F variation selector).
    preset = out[5]
    cfg = _find_qwen_config()
    if cfg:
        presets = cfg.get("_preset_prompts", [])
        check("preset_prompt is one the target actually offers",
              preset in presets, f"{preset!r} not in {len(presets)} presets")
    else:
        print("  skip  preset_prompt list check (ComfyUI-QwenVL not installed here)")
        check("preset_prompt is a non-empty string",
              isinstance(preset, str) and preset.strip() != "")

    # Edge cases that would otherwise produce an invalid node.
    ctx.eval("__warn = [];")
    ctx.eval('var __sky = ["t","SkyCaptioner-V1","8bit",true,0.0,128,-1,"fixed","/tmp/x.mp4"];')
    sky = _json.loads(ctx.eval("JSON.stringify(__got['Qwen2.5VL'].mapWidgetValues(__sky))"))
    warns = ctx.eval("__warn.join(' | ')")
    check("unknown model falls back", sky[0] == "Qwen2.5-VL-7B-Instruct")
    check("unknown model warns", "SkyCaptioner" in warns)
    check("quantization '8bit' maps", sky[1] == "8-bit (Balanced)")
    check("temperature 0 clamped to the target's floor", sky[8] == 0.1,
          "alexcong allowed 0; 1038lab's minimum is 0.1")
    check("seed -1 clamped to 1", sky[14] == 1,
          "alexcong used -1 for random; 1038lab's minimum is 1")
    check("a set video_path warns", "video_path" in warns,
          "the replacement takes a piped IMAGE, not a path")

    # Input remapping is by name, never by index.
    ctx.eval("""
        var newNode = {inputs: [{name:"image"}, {name:"video"}]};
        var mi = __got['Qwen2.5VL'].mapInputs;
        var __image = mi(0, "image", null, newNode);
        var __seed  = mi(1, "seed",  null, newNode);
    """)
    check("image maps to the image slot", ctx.eval("__image") == 0)
    check("a converted seed does NOT land on video", ctx.eval("__seed") != 1,
          "slot 1 on the target is the video input")
    check("an unmatched input is refused, not guessed", ctx.eval("__seed") == -1)

    # And when the target does expose the widget as a socket, use it.
    ctx.eval("""
        var withSeed = {inputs: [{name:"image"}, {name:"video"}, {name:"seed"}]};
        var __seed2 = __got['Qwen2.5VL'].mapInputs(1, "seed", null, withSeed);
    """)
    check("a seed socket is found by name when present", ctx.eval("__seed2") == 2)


# ─── 3b. frame-count formatting ──────────────────────────────────────────────

def test_batch_formats():
    print("\nbatch format / WAN helpers")
    try:
        import torch
    except ImportError:
        print("  skip  (no torch)")
        return
    bf = importlib.import_module("batpkg.bat_batch_format")
    wb = importlib.import_module("batpkg.bat_wan_batch_format")
    wc = importlib.import_module("batpkg.bat_wan_context_calculator")

    # These nodes pad but never trim: round_up off must not land below the input.
    for n in (30, 83):
        o = bf.BatBatchFormat().format("WAN (4k+1)", "nearest_compatible",
                                       "repeat_edge", "end", 81, 0, False, 0.5,
                                       image=torch.zeros(n, 4, 4, 3))
        check(f"Batch Format round_up off: {n} lands on the grid",
              o[5] >= n and (o[5] - 1) % 4 == 0, f"got {o[5]}")
    o = bf.BatBatchFormat().format("WAN (4k+1)", "nearest_compatible",
                                   "repeat_edge", "end", 81, 7, False, 0.5,
                                   image=torch.zeros(24, 4, 4, 3))
    check("round_up off still honours 'nearest' above the input (24+7 -> 29)",
          o[5] == 29, f"got {o[5]}")

    fmt = wb.VoltWanBatchFormat()
    for n in (83, 100):
        o = fmt.format("nearest_wan_compatible", "repeat_edge", "end", 81, 0,
                       81, 16, True, False, 0.5, image=torch.zeros(n, 4, 4, 3))
        check(f"WAN Batch Format round_up off: {n} lands on the grid",
              o[6] >= n and (o[6] - 1) % 4 == 0, f"got {o[6]}")
    for n, want in ((33, 33), (49, 49), (30, 33), (77, 77)):
        o = fmt.format("nearest_wan_compatible", "wan_inpaint_grey", "end", 81,
                       0, 81, 16, True, True, 0.5, image=torch.zeros(n, 4, 4, 3))
        check(f"a {n}-frame clip inside one window -> {want}", o[6] == want,
              f"got {o[6]}")
    o = fmt.format("nearest_wan_compatible", "wan_inpaint_grey", "end", 81, 0,
                   81, 16, True, True, 0.5, image=torch.zeros(81, 720, 1280, 3))
    check("81 frames + ref still snaps to a clean 2-window length", o[6] == 145,
          f"got {o[6]}")
    viz = o[3]
    check("window viz is small, not plate-sized",
          max(viz.shape[1], viz.shape[2]) <= 128 and viz.shape[0] == 145,
          str(tuple(viz.shape)))
    check("window viz keeps the plate aspect",
          abs(viz.shape[2] / viz.shape[1] - 1280 / 720) < 0.05,
          str(tuple(viz.shape)))

    out = wc.VoltWanContextCalculator().analyze(101, 81, 4, 16, True,
                                                "balanced", True)
    check("context calculator puts its report on the node",
          isinstance(out, dict) and out["ui"]["text"][0] == out["result"][0]
          and "sliding-context" in out["result"][0])
    check("context calculator keeps its six outputs", len(out["result"]) == 6)


def test_vace():
    print("\nVACE batch tool")
    try:
        import torch
    except ImportError:
        print("  skip  (no torch)")
        return
    vb = importlib.import_module("batpkg.bat_vace_batch")
    clip = torch.rand(5, 8, 8, 3)
    img, msk = vb.VaceBatchTool().build(81, False, 127, image_1=clip, index_1=10)
    check("a 5-frame keyframe clip fills frames 10..14",
          all(torch.allclose(img[10 + i], clip[i]) for i in range(5))
          and float(msk[10:15].max()) == 0.0)
    check("...and nothing past it", float(msk[15].min()) == 1.0)
    img, msk = vb.VaceBatchTool().build(12, False, 127, image_1=clip, index_1=10)
    check("a clip running past num_frames is clipped, not an error",
          img.shape[0] == 12 and torch.allclose(img[11], clip[1]))
    one = torch.rand(1, 8, 8, 3)
    img, msk = vb.VaceBatchTool().build(81, False, 127, image_1=one, index_1=40)
    check("a single-frame keyframe still lands on its index",
          torch.allclose(img[40], one[0]) and float(msk[40].max()) == 0.0
          and float(msk[41].min()) == 1.0)

    # A plate with no mask used to be premultiplied to flat grey — gone.
    plate = torch.rand(81, 8, 8, 3) * 0.5 + 0.25
    img, msk = vb.VaceBatchTool().build(81, True, 127, plate_image=plate)
    check("a plate without a mask keeps its pixels under premultiply",
          torch.allclose(img, plate) and float(msk.min()) == 1.0)
    km = torch.zeros(1, 8, 8)
    km[0, :4] = 1.0
    img, msk = vb.VaceBatchTool().build(81, True, 127, plate_image=plate,
                                        mask_1=km, index_1=20)
    check("...but a keyframe mask on it is still premultiplied",
          torch.allclose(img[20, :4], torch.full((4, 8, 3), 127 / 255))
          and torch.allclose(img[20, 4:], plate[20, 4:])
          and torch.allclose(img[21], plate[21]))
    pm = torch.zeros(81, 8, 8)
    pm[:, :, :4] = 1.0
    img, msk = vb.VaceBatchTool().build(81, True, 127, plate_image=plate, plate_mask=pm)
    check("a plate WITH a mask premultiplies exactly as before",
          torch.allclose(img[..., :4, :], torch.full((81, 8, 4, 3), 127 / 255))
          and torch.allclose(img[..., 4:, :], plate[..., 4:, :]))
    img, _ = vb.VaceBatchTool().build(81, False, 127, plate_image=plate)
    check("premultiply off is unchanged", torch.allclose(img, plate))

    # num_frames 0 = the plate's length.
    p33 = torch.rand(33, 8, 8, 3)
    img, msk = vb.VaceBatchTool().build(0, False, 127, plate_image=p33)
    check("num_frames 0 takes the plate's length", img.shape[0] == 33 and msk.shape[0] == 33)
    img, _ = vb.VaceBatchTool().build(0, False, 127, plate_mask=torch.zeros(17, 8, 8))
    check("...or the plate mask's when there's no plate image", img.shape[0] == 17)
    img, _ = vb.VaceBatchTool().build(0, False, 127, plate_image=p33, end_image=torch.rand(1, 8, 8, 3))
    check("...and end_image lands on the plate's last frame", img.shape[0] == 33)
    try:
        vb.VaceBatchTool().build(0, False, 127, image_1=clip, index_1=0)
        ok = False
    except ValueError as e:
        ok = "plate's length" in str(e)
    check("num_frames 0 with no plate is a clear error", ok)

    # A different aspect is still stretched, but no longer silently.
    import logging
    seen = []
    h = logging.Handler(); h.emit = lambda r: seen.append(r.getMessage())
    vb.logger.addHandler(h)
    try:
        vb.VaceBatchTool().build(5, False, 127, plate_image=torch.rand(5, 8, 16, 3),
                                 image_1=torch.rand(1, 8, 8, 3), index_1=2)
        vb.VaceBatchTool().build(5, False, 127, plate_image=torch.rand(5, 8, 16, 3),
                                 end_image=torch.rand(1, 4, 8, 3))
    finally:
        vb.logger.removeHandler(h)
    check("a keyframe of another aspect is named in a warning",
          any("image_1 is 8x8 but the batch is 16x8" in m for m in seen), seen)
    check("same aspect at another size says nothing", not any("end_image" in m for m in seen), seen)


def test_ref_aligner():
    print("\nref aligner preview sidecar")
    try:
        import torch
    except ImportError:
        print("  skip  (no torch)")
        return
    import tempfile
    ui_ref = importlib.import_module("batpkg.bat_ui_ref")
    ra = importlib.import_module("batpkg.bat_ref_aligner")
    tmp = tempfile.mkdtemp(prefix="bat_ui_ref_")
    orig = ui_ref._sidecar_dir
    ui_ref._sidecar_dir = lambda: tmp
    try:
        out = ra.RefAligner().align(torch.rand(1, 32, 48, 3), torch.rand(1, 20, 20, 3),
                                    0, 0, 1.0, 0.0, "edge_pixel", "128,128,128")
        ui = out["ui"]
        check("the base64 previews stay out of the history",
              set(ui) == {"bat_ui"}, str(sorted(ui)))
        full = ui_ref.load_ui(ui)
        check("...and resolve to the dict the editor always got",
              full is not None and full["plate_w"] == [48] and full["ref_h"] == [20]
              and full["plate"][0] and full["reference"][0])
        check("outputs unchanged in shape",
              tuple(out["result"][0].shape) == (1, 32, 48, 3)
              and tuple(out["result"][1].shape) == (1, 32, 48))
    finally:
        ui_ref._sidecar_dir = orig


def main():
    bc, bl, bs = load_pack_modules()
    test_registration()
    test_convert(bc)
    test_logic(bl)
    test_lists(bl)
    test_show(bs)
    test_batch_formats()
    test_vace()
    test_ref_aligner()
    test_migrations()
    test_show_js()
    test_vace_js()
    test_qwen_migration()
    test_migrations_skip_installed()

    print()
    if _failures:
        print(f"{len(_failures)} FAILED:")
        for f in _failures:
            print("  -", f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
