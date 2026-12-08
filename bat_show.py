"""
Display nodes — 🦇 Show Any / 🦇 Show Tensor Shape.
==================================================

Two debug readouts that print a value onto the node face.

Why these exist when core has ``PreviewAny``
--------------------------------------------
Core's "Preview as Text" outputs the *string rendering* of its input, not the
input. So it cannot sit inline on a wire — dropping it between two nodes
replaces an IMAGE with a description of an IMAGE. These pass the original
value straight through, so you can insert one mid-graph to look at what is
flowing without rebuilding the connection afterwards.

Nothing to show is not an error
-------------------------------
A readout is a debugging aid, so it must never be the thing that fails a
queue. Every way of reaching it with no value prints a sentence instead:

* **input not connected, or its source muted** — the frontend leaves the input
  out of the prompt, so ``value`` never reaches ``show()`` (the ``_ABSENT``
  default tells this apart from a real ``None``);
* **the source produced ``None``** — printed as such;
* **an empty list, string or batch** — named, not printed as ``[]``/blank.

The frontend refines the first case (it can see whether the source node is
muted, bypassed or a subgraph input) — see ``web/bat_show.js``.

There is no on/off switch (the old ``enabled`` toggle)
------------------------------------------------------
Both nodes are ``OUTPUT_NODE``s, because a debug readout is normally a dead
end and a node that is not an output node and has no consumer never runs.
Output nodes are unconditional execution roots, so a readout left in a
template pins its upstream branch into every queue.

Until December 2026 an ``enabled`` toggle switched that off: ``value`` is
lazy, and ``check_lazy_status`` only asked for it while enabled. Artists did
not understand the switch, and ComfyUI already has the right tool:
**bypass the node (Ctrl+B)**. A bypassed readout is not in the prompt at all,
so it pins nothing, and unlike the toggle it still passes the value through.

Old workflows keep working:

* saved graphs — ``web/bat_show.js`` rewrites the old widget value in
  ``configure()``: a readout saved *off* loads **bypassed**, and the stale
  ``enabled`` slot is dropped so the ``value`` link keeps its socket;
* API-format prompts (Nuke Bridge, Templates, farm jobs) never pass through the
  frontend and still post ``enabled``. ComfyUI drops inputs a node does not
  declare, so the old value is read back from the hidden ``PROMPT``; a legacy
  ``enabled: false`` still skips the upstream branch and outputs ``None``.
  That is why ``value`` stays lazy.

Inspired by ``ComfyUI-Easy-Use``'s ``easy showAnything`` and
``easy showTensorShape``, and by core's ``PreviewAny`` (itself from
rgthree-comfy's ``display_any``); see CREDITS in README.md.
"""

from .bat_types import ANY, _describe_tensor, describe

# Sentinel default for ``value``: an unwired input (or one whose source is
# muted) is absent from the call, which must read differently from a source
# that really produced ``None``.
_ABSENT = object()

#: Most characters sent to the browser per run. The panel shows the first
#: 20 000 of them (web/bat_show.js); Copy copies everything that was sent.
#: The cap keeps a multi-megabyte dict or string out of the websocket and the
#: history, which hold every run's ``ui`` payload in memory.
MAX_TEXT = 200_000

_ABSENT_TEXT = (
    "nothing to show: no value reached this node "
    "(input not connected, or its source is muted)"
)
_LEGACY_OFF_TEXT = (
    "off: this prompt still uses the old 'enabled' switch, so the upstream "
    "branch was not evaluated. Bypass the node (Ctrl+B) instead."
)


def _cap(text):
    """Trim ``text`` to ``MAX_TEXT`` characters, saying how much was cut."""
    if len(text) <= MAX_TEXT:
        return text
    return f"{text[:MAX_TEXT]}\n… (+{len(text) - MAX_TEXT:,} characters not sent)"


def _empty_text(value):
    """A sentence for an empty value, or None when ``value`` has content."""
    if value is None:
        return "None: the source node produced no value"
    if isinstance(value, str) and value == "":
        return "(empty string)"
    if isinstance(value, (list, tuple, dict)) and len(value) == 0:
        return f"(empty {type(value).__name__})"
    try:
        import torch
        if isinstance(value, torch.Tensor) and value.numel() == 0:
            return f"(empty tensor, shape {list(value.shape)})"
    except Exception:
        pass
    return None


def _panel_text(value):
    """``describe()``, except that tensors inside a dict are summarised.

    ``describe()`` renders dicts as JSON with ``default=str``, so a LATENT
    (``{"samples": tensor}``) came out as the tensor's full printout. It stays
    that way for Any To String / Convert Any, whose string output other nodes
    may rely on; the panel only needs the summary.
    """
    if isinstance(value, dict):
        import json

        def _default(o):
            try:
                import torch
                if isinstance(o, torch.Tensor):
                    return _describe_tensor(o)
            except Exception:
                pass
            return str(o)

        try:
            return json.dumps(value, indent=2, ensure_ascii=False, default=_default)
        except Exception:
            pass
    return describe(value)


def _legacy_off(prompt, unique_id):
    """True when an API-format prompt still carries the old ``enabled: false``."""
    try:
        node = (prompt or {}).get(str(unique_id)) or {}
        return node.get("inputs", {}).get("enabled") is False
    except Exception:
        return False


def _tensor_report(value, _depth=0):
    """Multi-line shape report for a tensor, or a list/dict of tensors."""
    pad = "  " * _depth

    try:
        import torch
    except Exception:
        torch = None

    if torch is not None and isinstance(value, torch.Tensor):
        shape = tuple(value.shape)
        lines = [f"{pad}shape   {list(shape)}"]

        # ComfyUI's IMAGE is BHWC and MASK is BHW. Labelling the dimensions is
        # the whole reason to look at this node, so guess the layout rather
        # than printing bare numbers.
        if len(shape) == 4:
            lines.append(f"{pad}layout  batch {shape[0]} · {shape[2]}x{shape[1]} · {shape[3]} ch")
        elif len(shape) == 3:
            lines.append(f"{pad}layout  batch {shape[0]} · {shape[2]}x{shape[1]} (mask-like)")

        lines.append(f"{pad}dtype   {str(value.dtype).replace('torch.', '')}")
        lines.append(f"{pad}device  {value.device}")
        try:
            if value.numel():
                if value.is_floating_point():
                    lines.append(f"{pad}range   {value.min().item():.6g} → {value.max().item():.6g}")
                    lines.append(f"{pad}mean    {value.mean().item():.6g}")
                else:
                    lines.append(f"{pad}range   {value.min().item()} → {value.max().item()}")
        except Exception:
            lines.append(f"{pad}range   <unreadable>")
        try:
            mb = value.element_size() * value.numel() / (1024 ** 2)
            lines.append(f"{pad}memory  {mb:,.1f} MiB")
        except Exception:
            pass
        return "\n".join(lines)

    if isinstance(value, (list, tuple)):
        if not value:
            return f"{pad}(empty {type(value).__name__})"
        out = [f"{pad}{type(value).__name__} of {len(value)}"]
        for i, item in enumerate(value[:4]):
            out.append(f"{pad}[{i}]")
            out.append(_tensor_report(item, _depth + 1))
        if len(value) > 4:
            out.append(f"{pad}… (+{len(value) - 4} more)")
        return "\n".join(out)

    if isinstance(value, dict):
        if not value:
            return f"{pad}(empty dict)"
        out = [f"{pad}dict of {len(value)}"]
        for k in list(value)[:6]:
            out.append(f"{pad}{k}:")
            out.append(_tensor_report(value[k], _depth + 1))
        if len(value) > 6:
            out.append(f"{pad}… (+{len(value) - 6} more keys)")
        return "\n".join(out)

    return f"{pad}{type(value).__name__}  {describe(value)}"


class _ShowBase:
    """Shared laziness and passthrough plumbing for the two readouts."""

    OUTPUT_NODE = True
    CATEGORY = "BAT/Logic"

    def check_lazy_status(self, prompt=None, unique_id=None, **kwargs):
        # Returning [] means the executor never evaluates whatever is upstream
        # of `value` — only a legacy `enabled: false` prompt wants that now.
        if _legacy_off(prompt, unique_id):
            return []
        # Only request `value` when it is wired: an unwired optional input is
        # absent from kwargs (a wired-but-unevaluated one arrives as None), and
        # asking for an absent input makes the executor raise NodeInputError —
        # which failed every queue that had an unwired readout parked in it.
        if "value" in kwargs and kwargs["value"] is None:
            return ["value"]
        return []

    @staticmethod
    def _ui(text, state):
        # `state` tells web/bat_show.js which case this is, so it can replace
        # the generic "no value" sentence with the specific reason it sees in
        # the graph (muted / bypassed source, empty subgraph input).
        return {"text": [_cap(text)], "bat_show_state": [state]}


def _value_input(tooltip):
    return (ANY, {"lazy": True, "tooltip": tooltip})


_HIDDEN = {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}


class BatShowAny:
    """Print any value on the node, and pass it through unchanged."""

    OUTPUT_NODE = True
    CATEGORY = "BAT/Logic"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "value": _value_input(
                    "Anything. To stop the readout costing anything in a "
                    "template, bypass the node (Ctrl+B): it then passes the "
                    "value through without evaluating a branch only it uses."),
            },
            "hidden": dict(_HIDDEN),
        }

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("value",)
    FUNCTION = "show"
    DESCRIPTION = (
        "Show any value as text on the node and pass it through unchanged. "
        "Bypass it (Ctrl+B) to park it in a template at no cost."
    )

    check_lazy_status = _ShowBase.check_lazy_status

    def show(self, value=_ABSENT, prompt=None, unique_id=None):
        if _legacy_off(prompt, unique_id):
            return {"ui": _ShowBase._ui(_LEGACY_OFF_TEXT, "off"), "result": (None,)}
        if value is _ABSENT:
            return {"ui": _ShowBase._ui(_ABSENT_TEXT, "absent"), "result": (None,)}
        empty = _empty_text(value)
        text = empty if empty is not None else _panel_text(value)
        return {
            "ui": _ShowBase._ui(text, "empty" if empty is not None else "value"),
            "result": (value,),
        }


class BatShowTensorShape:
    """Report a tensor's shape, dtype, device, range and size."""

    OUTPUT_NODE = True
    CATEGORY = "BAT/Logic"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "value": _value_input(
                    "A tensor, or a list/dict containing tensors. Bypass the "
                    "node (Ctrl+B) to park it in a template at no cost."),
            },
            "hidden": dict(_HIDDEN),
        }

    RETURN_TYPES = (ANY, "STRING")
    RETURN_NAMES = ("value", "info")
    FUNCTION = "show"
    DESCRIPTION = (
        "Shape, dtype, device, value range and memory size of a tensor — or of "
        "every tensor inside a list or dict. Passes the value through."
    )

    check_lazy_status = _ShowBase.check_lazy_status

    def show(self, value=_ABSENT, prompt=None, unique_id=None):
        if _legacy_off(prompt, unique_id):
            return {"ui": _ShowBase._ui(_LEGACY_OFF_TEXT, "off"), "result": (None, "")}
        if value is _ABSENT:
            return {"ui": _ShowBase._ui(_ABSENT_TEXT, "absent"), "result": (None, "")}
        empty = _empty_text(value)
        text = empty if empty is not None else _tensor_report(value)
        return {
            "ui": _ShowBase._ui(text, "empty" if empty is not None else "value"),
            "result": (value, text),
        }
