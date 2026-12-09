#!/usr/bin/env python
"""
🦇 HDR Tonal Composite on ComfyUI's compute device.

The composite runs chunk by chunk on ComfyUI's device (the GPU when there is
one) and copies each chunk's results back into outputs on the inputs' device.
Out of GPU memory, the whole run is redone on the CPU.

* Everywhere (CI included): outputs land on the inputs' device; an
  inference-mode batch works; the out-of-memory fallback gives the CPU result.
* With a GPU: the GPU result matches the CPU one (float tolerance) for
  display, linear and the exposure-match ratio, and the run is timed.

    python tests/verify_hdr_tonal_gpu.py
"""

import os
import sys
import time
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
COMFY = os.path.dirname(os.path.dirname(PACK))
sys.path.insert(0, COMFY)

# ── ComfyUI's `server` module, enough for the route decorators ───────────────
class _Routes:
    def _deco(self, *a, **k):
        def wrap(fn):
            return fn
        return wrap
    get = post = put = delete = patch = _deco


_server = types.ModuleType("server")
_server.PromptServer = types.SimpleNamespace(
    instance=types.SimpleNamespace(routes=_Routes(),
                                   send_sync=lambda *a, **k: None))
_server.web = types.SimpleNamespace(Response=object, json_response=object,
                                    FileResponse=object)
sys.modules.setdefault("server", _server)

import importlib.util                                 # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "batpack", os.path.join(PACK, "__init__.py"),
    submodule_search_locations=[PACK])
batpack = importlib.util.module_from_spec(_spec)
sys.modules["batpack"] = batpack
_spec.loader.exec_module(batpack)
hdr = sys.modules["batpack.bat_hdr_tonal_composite"]

_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


def inputs(n=6, h=96, w=160, seed=3):
    g = torch.Generator().manual_seed(seed)
    with torch.inference_mode():                     # what ComfyUI 0.45 hands a node
        plate = torch.rand(n, h, w, 3, generator=g)
        hdr_ai = plate ** 2.2 * (1.0 + 6.0 * torch.rand(n, h, w, 3, generator=g))
    return plate, hdr_ai


def run(node, plate, hdr_ai):
    return node.composite(plate, hdr_ai, linear_out_primaries="rec2020")["result"]


def main():
    node = hdr.BatHDRTonalComposite()
    plate, hdr_ai = inputs()

    print("\ndevice handling (CPU)")
    real_dev = hdr._compute_device
    hdr._compute_device = lambda: torch.device("cpu")
    try:
        cpu = run(node, plate, hdr_ai)
    finally:
        hdr._compute_device = real_dev
    check("an inference-mode batch composites; outputs on the inputs' device",
          cpu[0].device == plate.device and tuple(cpu[0].shape) == tuple(plate.shape))

    real_on = hdr.BatHDRTonalComposite._run_many_on
    seen = []

    def oom_on_gpu(self, dev, *a, **k):
        seen.append(str(dev))
        if dev.type != "cpu":
            raise torch.cuda.OutOfMemoryError("fake")
        return real_on(self, dev, *a, **k)
    hdr._compute_device = lambda: types.SimpleNamespace(type="cuda")
    hdr.BatHDRTonalComposite._run_many_on = oom_on_gpu
    try:
        fell = run(node, plate, hdr_ai)
    finally:
        hdr._compute_device = real_dev
        hdr.BatHDRTonalComposite._run_many_on = real_on
    check("out of GPU memory: redone on the CPU, same result",
          seen[-1] == "cpu" and all(torch.equal(a, b) for a, b in zip(cpu[:2], fell[:2])), str(seen))

    print("\nmatch_scope = per_frame is per FRAME, whatever the chunk size")
    # Four frames whose HDR sits at four different exposures, so each needs
    # its own match ratio. Each frame composited on its own is the reference:
    # a one-frame clip cannot be chunked, so its k is that frame's k.
    g = torch.Generator().manual_seed(11)
    pf_plate = torch.rand(4, 48, 64, 3, generator=g)
    gains = torch.tensor([0.25, 1.0, 4.0, 16.0]).reshape(4, 1, 1, 1)
    pf_hdr = pf_plate ** 2.2 * gains * (1.0 + 2.0 * torch.rand(4, 48, 64, 3, generator=g))
    hdr._compute_device = lambda: torch.device("cpu")
    saved = hdr._CHUNK_BYTES
    try:
        alone = [node.composite(pf_plate[i:i + 1], pf_hdr[i:i + 1],
                                match_scope="per_frame",
                                preview_resolution="256")["result"][1]
                 for i in range(4)]
        ref = torch.cat(alone)
        res = {}
        for label, cb in (("one frame per chunk", 1), ("whole clip in one chunk", 1 << 30)):
            hdr._CHUNK_BYTES = cb
            res[label] = node.composite(pf_plate, pf_hdr, match_scope="per_frame",
                                        preview_resolution="256")["result"][1]
    finally:
        hdr._CHUNK_BYTES = saved
        hdr._compute_device = real_dev
    for label, lin in res.items():
        d = float(((lin - ref).abs() / ref.abs().clamp(min=1e-3)).max())
        check(f"per_frame, {label}: each frame == that frame alone (rel < 1e-5)",
              d < 1e-5, f"max rel diff {d:.3e}")

    if not torch.cuda.is_available():
        print("  skip  GPU parity (no CUDA here)")
    else:
        print("\nGPU parity")
        gpu_dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        # Small by default: enough to prove CPU == GPU at a real frame size
        # on a shared card. HDR_GPU_FRAMES raises it for a timing run.
        nf = int(os.environ.get("HDR_GPU_FRAMES", "4"))
        big_plate, big_hdr = inputs(n=nf, h=1080, w=1920, seed=5)
        hdr._compute_device = lambda: torch.device("cpu")
        t0 = time.perf_counter()
        c = run(node, big_plate, big_hdr)
        t_cpu = time.perf_counter() - t0
        hdr._compute_device = lambda: gpu_dev
        run(node, plate, hdr_ai)                     # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g = run(node, big_plate, big_hdr)
        torch.cuda.synchronize()
        t_gpu = time.perf_counter() - t0
        hdr._compute_device = real_dev
        d_disp = float((c[0] - g[0]).abs().max())
        d_lin = float(((c[1] - g[1]).abs() / c[1].abs().clamp(min=1.0)).max())
        print(f"  ..    {name}: {nf} x 1920x1080, CPU {t_cpu:.2f}s, GPU {t_gpu:.2f}s "
              f"({t_cpu / max(t_gpu, 1e-9):.1f}x)")
        check("GPU == CPU: image_out (max abs diff < 1e-4)", d_disp < 1e-4, f"{d_disp:.2e}")
        check("GPU == CPU: linear_out (relative < 1e-4)", d_lin < 1e-4, f"{d_lin:.2e}")
        check("outputs come back on the inputs' device (CPU)", g[0].device.type == "cpu")
        print(f"  ..    peak VRAM allocated by this process: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
