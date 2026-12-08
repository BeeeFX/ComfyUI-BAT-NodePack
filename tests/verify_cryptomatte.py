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
    spec = importlib.util.spec_from_file_location("bat_exr_layers", os.path.join(PACK, "bat_exr_layers.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
          opt.get("placeholder") == "car*, -car_wheel (needs metadata)" and opt.get("default") == "")
    check("manifest read from the Loader's metadata", m._manifest_ids(meta, "CryptoObject00") == ID,
          m._manifest_ids(meta, "CryptoObject00"))
    check("a sequence's metadata list uses its first header",
          m._manifest_ids(json.dumps([json.loads(meta), {}]), "CryptoObject00") == ID)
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

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
