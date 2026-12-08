#!/usr/bin/env python
"""
Outputs nothing reads are not built (BAT review, December 2026), CPU only:

* SeC / SAM 3.1 `preview` overlay (a second full batch), Merge Mattes'
  added / removed / trust_zone, Despill's premultiplied / comp: 1x1 stubs when
  unwired, full and unchanged when wired or when it can't tell.
* Each declares the hidden PROMPT but not UNIQUE_ID, and bat_prompt_hooks
  keys the cache on the wiring.

    python tests/verify_seg_outputs.py
"""

import importlib
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


try:
    import torch
    from comfy_execution.utils import CurrentNodeContext
except ImportError as e:
    print(f"skip  ({e})")
    sys.exit(0)


def load(name):
    if "segout" not in sys.modules:
        pkg = types.ModuleType("segout")
        pkg.__path__ = [PACK]
        sys.modules["segout"] = pkg
    return importlib.import_module(f"segout.{name}")


def prompt_reading(node_class, slots):
    p = {"5": {"class_type": node_class, "inputs": {}}}
    for i, s in enumerate(slots):
        p[f"9{i}"] = {"class_type": "X", "inputs": {"v": ["5", s]}}
    return p


def main():
    torch.manual_seed(0)
    n, H, W = 4, 24, 32
    fg, alpha = torch.rand(n, H, W, 3), torch.rand(n, H, W)

    print("\nDespill")
    ds = load("bat_despill")
    full = ds.BatDespill().run(fg, alpha, "srgb", "green", 0.8, "black")["result"]
    with CurrentNodeContext("p", "5", None):
        r = ds.BatDespill().run(fg, alpha, "srgb", "green", 0.8, "black",
                                prompt=prompt_reading("Bat_Despill", [0]))["result"]
    check("only foreground read: premultiplied and comp are stubs",
          tuple(r[1].shape) == (1, 1, 1, 3) and tuple(r[2].shape) == (1, 1, 1, 3))
    check("foreground unchanged", torch.equal(r[0], full[0]))
    with CurrentNodeContext("p", "5", None):
        r = ds.BatDespill().run(fg, alpha, "srgb", "green", 0.8, "black",
                                prompt=prompt_reading("Bat_Despill", [2]))["result"]
    check("comp read: built, and identical", torch.equal(r[2], full[2]) and tuple(r[1].shape) == (1, 1, 1, 3))

    print("\nMerge Mattes")
    mm = load("bat_merge_mattes")
    p, s = (torch.rand(n, H, W) > 0.5).float(), torch.rand(n, H, W)
    ref = mm.merge_mattes(p, s)
    got = mm.merge_mattes(p, s, want=(False, False, False))
    check("merged unchanged without the debug outputs", torch.equal(got[0], ref[0]))
    check("debug outputs are stubs when unread", all(tuple(t.shape) == (1, 1, 1) for t in got[1:]))
    got = mm.merge_mattes(p, s, want=(False, False, True))
    check("trust_zone built when read, identical", torch.equal(got[3], ref[3]))

    print("\nsegmenter preview")
    rt = load("bat_sec_runtime")
    masks = (torch.rand(n, H, W) > 0.5).float()
    with CurrentNodeContext("p", "5", None):
        stub = rt.preview_output(fg, masks, rt.MASK_PREVIEW_DEFAULT, prompt_reading("Bat_SecSegmenter", [0]))
        built = rt.preview_output(fg, masks, rt.MASK_PREVIEW_DEFAULT, prompt_reading("Bat_SecSegmenter", [1]))
    check("unread preview is a stub", tuple(stub.shape) == (1, 1, 1, 3))
    check("read preview is the overlay",
          torch.equal(built, rt.draw_mask_overlay(fg, masks, rt.MASK_PREVIEW_DEFAULT)))
    check("no prompt: built (can't tell)", tuple(rt.preview_output(fg, masks, rt.MASK_PREVIEW_DEFAULT, None).shape) == (n, H, W, 3))

    print("\nhidden inputs and cache keying")
    hooks = load("bat_prompt_hooks")
    for mod, cls, key in (("bat_despill", "BatDespill", "Bat_Despill"),
                          ("bat_merge_mattes", "BatMergeMattes", "Bat_MergeMattes")):
        hidden = getattr(load(mod), cls).INPUT_TYPES().get("hidden", {})
        check(f"{cls}: PROMPT, no UNIQUE_ID", "PROMPT" in hidden.values() and "UNIQUE_ID" not in hidden.values())
        check(f"{key} is keyed by the prompt hook", key in hooks._PRUNED_GROUPS)
    for key in ("Bat_SecSegmenter", "Bat_Sam31Segmenter"):
        check(f"{key} preview keyed by the prompt hook", hooks._PRUNED_GROUPS.get(key) == ((1,),))

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
