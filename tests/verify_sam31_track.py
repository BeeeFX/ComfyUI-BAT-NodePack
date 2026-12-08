#!/usr/bin/env python
"""
CPU checks for 🦇 SAM 3.1 Segmenter's tracking ranges (bat_sam31_runtime.track).

No GPU and no SAM weights: ComfyUI's modules are stubbed and the network is a
fake whose mask for a frame is that frame's own content (pixels above 0.5), so
any frame put in the wrong place shows up. The tracker is driven the way core's
is (only .shape/.device/.dtype and one-frame slices), which is the contract the
reversed view relies on.

1. forward / backward / bidirectional, with and without max_frames, give the
   same masks as the old flip-and-copy implementation, frame for frame;
2. the backward pass never materialises a reversed copy of the clip;
3. the bidirectional annotation frame comes from the forward pass;
4. the run registry packs masks exactly and drops old runs past its byte cap.

    python tests/verify_sam31_track.py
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
    import torch.nn.functional as F
except ImportError:
    print("skip  (no torch)")
    sys.exit(0)


def unpack_masks(packed):
    """Copy of core's comfy.ldm.sam3.tracker.unpack_masks."""
    bits = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=packed.device)
    return (packed.unsqueeze(-1) & bits).bool().view(*packed.shape[:-1], -1)


def pack_masks(m):
    """[n,K,h,w] bool -> [n,K,h,w//8] uint8, inverse of unpack_masks."""
    bits = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)
    m = m.view(*m.shape[:-1], m.shape[-1] // 8, 8).to(torch.uint8)
    return (m * bits).sum(-1).to(torch.uint8)


def stub_comfy():
    comfy = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.load_model_gpu = lambda p: None
    mm.get_torch_device = lambda: torch.device("cpu")
    utils = types.ModuleType("comfy.utils")

    class ProgressBar:
        def __init__(self, n):
            self.n = n

        def update(self, k):
            pass
    utils.ProgressBar = ProgressBar
    sd = types.ModuleType("comfy.sd")
    ldm = types.ModuleType("comfy.ldm")
    sam3 = types.ModuleType("comfy.ldm.sam3")
    tracker = types.ModuleType("comfy.ldm.sam3.tracker")
    tracker.unpack_masks = unpack_masks
    fp = types.ModuleType("folder_paths")
    fp.get_filename_list = lambda f: []
    for name, mod in {"comfy": comfy, "comfy.model_management": mm, "comfy.utils": utils, "comfy.sd": sd,
                      "comfy.ldm": ldm, "comfy.ldm.sam3": sam3, "comfy.ldm.sam3.tracker": tracker,
                      "folder_paths": fp}.items():
        sys.modules[name] = mod
    comfy.model_management, comfy.utils, comfy.sd = mm, utils, sd


class FakeNet:
    """forward_video that reads frames the way core's tracker does."""

    def __init__(self):
        self.saw_full_tensor = False

    def forward_video(self, images, initial_masks, pbar=None, **kw):
        n = images.shape[0]
        _ = (images.device, images.dtype)
        rows = []
        for i in range(n):
            f = images[i:i + 1]                       # [1,3,H,W], like _prep_frame
            small = F.interpolate(f[:, :1].float(), size=(8, 16), mode="nearest")[:, 0] > 0.5
            rows.append(small)
        packed = pack_masks(torch.stack(rows, 0))    # [n,1,8,2]
        return {"packed_masks": packed}


class FakeModel:
    name = "fake"
    multiplex = True

    def __init__(self):
        self.net = FakeNet()

    def prepare(self):
        return self.net, torch.device("cpu"), torch.float32

    def text_prompts(self, *a):
        return []


def old_track(rt, model, frames, init, k, direction, max_frames):
    """The pre-December implementation (flip copies), for comparison."""
    N, H, W = frames.shape[:3]
    out = torch.zeros(N, H, W)
    net, device, dtype = model.prepare()
    span = N if max_frames < 0 else max_frames + 1
    fwd = (k, min(N, k + span))
    bwd = (max(0, k - span + 1), k + 1)

    def one(fr):
        res = net.forward_video(images=fr[..., :3].movedim(-1, 1), initial_masks=None)
        m = unpack_masks(res["packed_masks"][:, 0]).unsqueeze(1).float()
        return (F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False)[:, 0] > 0.5).float()
    if direction in ("bidirectional", "forward"):
        out[fwd[0]:fwd[1]] = one(frames[fwd[0]:fwd[1]])
    if direction in ("bidirectional", "backward") and (k > 0 or direction == "backward"):
        back = torch.flip(one(torch.flip(frames[bwd[0]:bwd[1]], dims=[0])), dims=[0])
        if direction == "bidirectional":
            out[bwd[0]:k] = back[:-1]
        else:
            out[bwd[0]:bwd[1]] = back
    return out


def main():
    stub_comfy()
    pkg = types.ModuleType("batpkg")
    pkg.__path__ = [PACK]
    sys.modules["batpkg"] = pkg
    rt = importlib.import_module("batpkg.bat_sam31_runtime")

    print("\nreversed view")
    base = torch.arange(10).float().view(10, 1, 1, 1)
    v = rt._ReversedFrames(base)
    check("shape/len", tuple(v.shape) == (10, 1, 1, 1) and len(v) == 10)
    check("v[0:1] is the last frame", float(v[0:1][0]) == 9.0)
    check("v[2:5] is frames 7,6,5", v[2:5].flatten().tolist() == [7.0, 6.0, 5.0])
    check("v[3] is frame 6", float(v[3]) == 6.0)
    check("an empty slice is empty", v[5:5].shape[0] == 0)

    print("\ntrack() against the old implementation")
    torch.manual_seed(0)
    N, H, W = 23, 16, 32
    frames = torch.rand(N, H, W, 3)
    init = torch.ones(1, H, W, dtype=torch.bool)
    model = FakeModel()
    for direction in ("forward", "backward", "bidirectional"):
        for k in (0, 7, N - 1):
            for mf in (-1, 0, 4):
                new = rt.track(model, frames, init, [0], annotation_idx=k, direction=direction, max_frames=mf)
                old = old_track(rt, model, frames, init, k, direction, mf)
                if not torch.equal(new, old):
                    diff = (new != old).any(-1).any(-1).nonzero().flatten().tolist()
                    check(f"{direction} k={k} max_frames={mf}", False, f"frames differ: {diff}")
                    break
            else:
                continue
            break
        else:
            check(f"{direction}: identical masks for every annotation frame and range", True)

    print("\nno reversed copy of the clip")
    seen = []
    orig_flip = torch.flip

    def spy_flip(t, dims):
        seen.append(tuple(t.shape))
        return orig_flip(t, dims)
    torch.flip = spy_flip
    try:
        rt.track(model, frames, init, [0], annotation_idx=15, direction="bidirectional")
    finally:
        torch.flip = orig_flip
    check("only one-frame flips (no span-sized copy)", all(s[0] <= 1 for s in seen), seen[:5])

    print("\ngrey clips and 4-D masks")
    grey = frames[..., :1].clone()
    g = rt.track(model, grey, init, [0], annotation_idx=7, direction="bidirectional")
    rgbref = rt.track(model, grey.expand(-1, -1, -1, 3).contiguous(), init, [0],
                      annotation_idx=7, direction="bidirectional")
    check("a 1-channel clip tracks like its RGB version", torch.equal(g, rgbref))
    check("rgb3 is a view for grey (no copy)", rt.rgb3(grey).data_ptr() == grey.data_ptr())
    import ast
    seg_src = open(os.path.join(PACK, "bat_sam31_segmenter.py"), encoding="utf-8").read()
    fn = next(n for n in ast.parse(seg_src).body if isinstance(n, ast.FunctionDef) and n.name == "_mask_seed")
    ns = {"F": F}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "seg", "exec"), ns)
    m3 = (torch.rand(5, 16, 32) > 0.5).float()
    want = ns["_mask_seed"](m3, 2, 16, 32)
    check("a [B,H,W,1] mask seeds like [B,H,W]", torch.equal(ns["_mask_seed"](m3[..., None], 2, 16, 32), want))
    check("a [B,1,H,W] mask seeds like [B,H,W]", torch.equal(ns["_mask_seed"](m3[:, None], 2, 16, 32), want))
    check("a [H,W] mask still works", torch.equal(ns["_mask_seed"](m3[2], 0, 16, 32), want))

    print("\nrun registry")
    reg = rt.FrameSource()
    m = (torch.rand(5, 9, 21) > 0.5).float()
    tok = reg.register(frames[:5, :9, :21], m, {})
    got = [reg.mask(tok, i) for i in range(5)]
    check("chunked packing round-trips exactly", all((g == (m[i] > 0.5).numpy()).all() for i, g in enumerate(got)))
    reg.MAX_BYTES = 3 * 5 * 9 * 3       # room for ~3 runs of this size
    toks = [reg.register(frames[:5, :9, :21], m, {}) for _ in range(6)]
    check("old runs dropped past the byte cap", reg.get(toks[0]) is None and reg.get(toks[-1]) is not None)
    reg.MAX_BYTES = 1
    last = reg.register(frames[:5, :9, :21], m, {})
    check("the newest run is always kept", reg.get(last) is not None)

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
