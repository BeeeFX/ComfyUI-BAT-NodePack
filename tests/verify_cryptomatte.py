#!/usr/bin/env python
"""
Checks for 🦇 Cryptomatte Matte's pick frame and pick-by-name. CPU only.

A synthetic CryptoObject00 rank: "car" is there from frame 0, "tree" only
enters on frame 2, which is exactly what frame-0-only picking could never
select. Ids are the manifest's 32-bit hashes reinterpreted as floats, as in a
real render.

    python tests/verify_cryptomatte.py
"""

import importlib.util
import json
import os
import struct
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


def load():
    srv = types.ModuleType("server")
    srv.PromptServer = types.SimpleNamespace(instance=None)
    sys.modules.setdefault("server", srv)
    # As a package member, so its `from . import bat_interrupt` resolves.
    if "cryptopkg" not in sys.modules:
        pkg = types.ModuleType("cryptopkg")
        pkg.__path__ = [PACK]
        sys.modules["cryptopkg"] = pkg
    spec = importlib.util.spec_from_file_location(
        "cryptopkg.bat_exr_layers", os.path.join(PACK, "bat_exr_layers.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cryptopkg.bat_exr_layers"] = mod
    spec.loader.exec_module(mod)
    return mod


def f32(hexid):
    return struct.unpack(">f", bytes.fromhex(hexid))[0]


def old_matte(pairs, target_ids, frames, h, w):
    """The pre-isin loop, kept as the reference for distinct ids."""
    mask = torch.zeros((frames, h, w), dtype=torch.float32)
    for f in range(frames):
        for tid in target_ids:
            tol = 1e-5 * abs(tid)
            for ids, cov in pairs:
                mask[f].addcmul_(cov[f], (ids[f] - tid).abs_().le_(tol))
    return mask.clamp_(0.0, 1.0)


def test_many_ids_and_cancel(m, node):
    print("\nmany ids: exact matching, same matte, cancellable")
    # Two objects one float32 ulp apart — a real hash collision distance, and
    # well inside the old 1e-5 relative tolerance.
    near = {"lamp": "3f800000", "lamp_shade": "3f800001"}
    rank = torch.zeros(2, 8, 8, 4)
    rank[:, :, :4, 0] = f32(near["lamp"])
    rank[:, :, 4:, 0] = f32(near["lamp_shade"])
    rank[..., 1] = 1.0
    meta = json.dumps({"subimages": [{"extra_attributes": {
        "cryptomatte/n1/name": "CryptoObject",
        "cryptomatte/n1/manifest": json.dumps(near)}}]})
    _, mk = node.get_matte({"CryptoObject00": rank}, "CryptoObject00",
                           names="lamp", metadata=meta)
    check("ids one ulp apart are not merged ('lamp' leaves 'lamp_shade' out)",
          float(mk[:, :, :4].min()) == 1.0 and float(mk[:, :, 4:].max()) == 0.0,
          f"lamp_shade coverage picked up: {float(mk[:, :, 4:].max())}")

    # 300 objects with random hashes across two ranks (four id/coverage
    # pairs); a wildcard picks about a third of them.
    g = torch.Generator().manual_seed(7)
    hexes, seen = {}, []
    while len(hexes) < 300:
        exp = int(torch.randint(1, 254, (1,), generator=g))
        mant = int(torch.randint(0, 1 << 23, (1,), generator=g))
        hx = f"{(exp << 23) | mant:08x}"
        v = f32(hx)
        if any(abs(v - o) <= 1e-4 * abs(o) for o in seen):
            continue                 # keep them distinct for the old reference
        seen.append(v)
        hexes[f"obj_{len(hexes):03d}"] = hx
    ids = torch.tensor(seen, dtype=torch.float32)
    fr, hh, ww = 3, 40, 48
    ranks = {}
    for r in ("CryptoObject00", "CryptoObject01"):
        t = torch.zeros(fr, hh, ww, 4)
        for c in (0, 2):
            t[..., c] = ids[torch.randint(0, 300, (fr, hh, ww), generator=g)]
            t[..., c + 1] = torch.rand(fr, hh, ww, generator=g) * 0.5
        ranks[r] = t
    meta = json.dumps({"subimages": [{"extra_attributes": {
        "cryptomatte/m1/name": "CryptoObject",
        "cryptomatte/m1/manifest": json.dumps(hexes)}}]})
    _, got = node.get_matte(ranks, "CryptoObject00", names="obj_1*", metadata=meta)
    want_ids = {f32(v) for k, v in hexes.items() if k.startswith("obj_1")}
    pairs = node._rank_group(ranks, "CryptoObject00", hh, ww)
    ref = old_matte(pairs, want_ids, fr, hh, ww)
    d = float((got - ref).abs().max())
    check("a wildcard over 100 of 300 distinct ids == the old per-id loop",
          d < 1e-6 and float(ref.sum()) > 0.0, f"max diff {d:.3e}")

    class Cancelled(Exception):
        pass

    calls = []

    def cancel():
        calls.append(1)
        raise Cancelled()

    intr = getattr(m, "_interrupt", None)
    if intr is None:
        check("the per-frame loop checks for Cancel", False, "no _interrupt in the module")
        return
    saved = intr.check
    intr.check = cancel
    try:
        node.get_matte(ranks, "CryptoObject00", names="obj_1*", metadata=meta)
        raised = False
    except Cancelled:
        raised = True
    finally:
        intr.check = saved
    check("the per-frame loop checks for Cancel (and it propagates)", raised and calls)


HEX = {"car": "3f800000", "tree": "40000000"}           # 1.0 and 2.0
ID = {k: struct.unpack(">f", bytes.fromhex(v))[0] for k, v in HEX.items()}
F, H, W = 4, 16, 24


def make():
    rank = torch.zeros(F, H, W, 4)
    rank[:, 2:8, 2:8, 0] = ID["car"]        # car: every frame, top-left
    rank[:, 2:8, 2:8, 1] = 1.0
    rank[2:, 8:14, 12:20, 0] = ID["tree"]   # tree: from frame 2, bottom-right
    rank[2:, 8:14, 12:20, 1] = 1.0
    meta = {"subimages": [{"extra_attributes": {
        "cryptomatte/abc1234/name": "CryptoObject",
        "cryptomatte/abc1234/manifest": json.dumps(HEX)}}]}
    return {"CryptoObject00": rank}, json.dumps(meta)


def main():
    m = load()
    node = m.BatCryptomatteMatte()
    crypto, meta = make()
    tree_pt = json.dumps([{"x": 15, "y": 10}])
    car_pt = json.dumps([{"x": 4, "y": 4}])

    print("\npick frame")
    _, mk0 = node.get_matte(crypto, "CryptoObject00", positive_coords=tree_pt)
    check("frame 0 (default): the tree isn't there yet, nothing picked", float(mk0.sum()) == 0.0)
    _, mk2 = node.get_matte(crypto, "CryptoObject00", positive_coords=tree_pt, pick_frame=2)
    check("pick_frame 2: the tree is picked", float(mk2[2, 10, 15]) == 1.0 and float(mk2[3, 10, 15]) == 1.0)
    check("...and the matte is empty before it enters", float(mk2[0].sum()) == 0.0)
    _, mkfar = node.get_matte(crypto, "CryptoObject00", positive_coords=tree_pt, pick_frame=99)
    check("a pick frame past the end reads the last frame", torch.equal(mkfar, mk2))
    _, old = node.get_matte(crypto, "CryptoObject00", positive_coords=car_pt)
    check("old call (no new inputs): the car, as before", float(old[0, 4, 4]) == 1.0 and float(old[2, 10, 15]) == 0.0)

    print("\nby name")
    opt = m.BatCryptomatteMatte.INPUT_TYPES()["optional"]["names"][1]
    check("`names` shows the syntax as a placeholder while empty",
          opt.get("placeholder") == "car*, -wheel" and opt.get("default") == "")
    check("manifest read from the Loader's metadata", m._manifest_ids(meta, "CryptoObject00") == ID,
          m._manifest_ids(meta, "CryptoObject00"))
    check("an older sequence's metadata list uses its first header",
          m._manifest_ids(json.dumps([json.loads(meta), {}]), "CryptoObject00") == ID)
    folded = {"frames": 2, "common": json.loads(meta), "per_frame": [{}, {}]}
    check("a folded sequence's metadata (shared header once) reads the same",
          m._manifest_ids(json.dumps(folded), "CryptoObject00") == ID)
    _, mt = node.get_matte(crypto, "CryptoObject00", names="tree", metadata=meta)
    check("names 'tree' == clicking the tree on frame 2", torch.equal(mt, mk2))
    _, mall = node.get_matte(crypto, "CryptoObject00", names="*", metadata=meta)
    check("'*' picks both", float(mall[2, 4, 4]) == 1.0 and float(mall[2, 10, 15]) == 1.0)
    _, mx = node.get_matte(crypto, "CryptoObject00", names="*, -car", metadata=meta)
    check("'*, -car' leaves the car out", float(mx[2, 4, 4]) == 0.0 and float(mx[2, 10, 15]) == 1.0)
    _, mboth = node.get_matte(crypto, "CryptoObject00", positive_coords=car_pt, names="tree", metadata=meta)
    check("points and names add up", float(mboth[2, 4, 4]) == 1.0 and float(mboth[2, 10, 15]) == 1.0)
    try:
        node.get_matte(crypto, "CryptoObject00", names="tree")
        ok = False
    except ValueError as e:
        ok = "metadata" in str(e)
    check("names without the manifest: a clear error naming `metadata`", ok)
    _, none = node.get_matte(crypto, "CryptoObject00", names="lamp", metadata=meta)
    check("a name not in the manifest: empty matte (warned), no crash", float(none.sum()) == 0.0)

    test_many_ids_and_cancel(m, node)

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
