#!/usr/bin/env python
"""
SeC's propagation loop must not keep every frame of a backward pass in RAM.

The vendored loop caches decoded frames (the current one, the previous one for
the scene-change test, and the MLLM memory frames). Upstream evicted only
``min(frame_cache)``: going backward that is the newest frame, so nothing was
ever freed and 300 frames of 4K held ~7.5 GB. ``evict_frame_cache`` is pulled
out of bat_sec/inference/modeling_sec.py with ``ast`` (importing the module
needs transformers/peft, which CI doesn't install) and driven with the loop's
exact access pattern, forward and backward. Also checks that trimming the MLLM
memory list keeps exactly the entries the loop reads.

    python tests/verify_sec_frame_cache.py
"""

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
SRC = os.path.join(PACK, "bat_sec", "inference", "modeling_sec.py")
_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


def load_helper():
    tree = ast.parse(open(SRC, encoding="utf-8").read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "evict_frame_cache")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), SRC, "exec"), ns)
    return ns["evict_frame_cache"]


def old_evict(cache, frame_idx, reverse, keep=()):
    oldest = min(cache)
    if oldest < frame_idx - 5:
        del cache[oldest]


def run(evict, reverse, n=300, start=None, memory=(150,)):
    """The loop's access pattern: frame_idx and frame_idx-1, memory frames on a cut."""
    start = (n - 1) if reverse and start is None else (start or 0)
    order = range(start, -1, -1) if reverse else range(start, n)
    cache, peak = {}, 0
    for i, f in enumerate(order):
        cache[f] = f
        if f - 1 >= 0:
            cache[f - 1] = f - 1
        if i % 50 == 0:                     # a scene change re-reads the memory frames
            for m in memory:
                cache[m] = m
        peak = max(peak, len(cache))
        if len(cache) > 10:
            evict(cache, f, reverse, keep=memory)
    return peak, cache


def main():
    evict = load_helper()
    print("\nframe cache")
    old_peak, _ = run(old_evict, reverse=True)
    check("the old rule really leaks going backward (documents the bug)", old_peak >= 290, old_peak)
    for reverse in (False, True):
        peak, cache = run(evict, reverse)
        d = "backward" if reverse else "forward"
        check(f"{d}: the cache stays small", peak <= 16, peak)
        check(f"{d}: memory frames survive eviction", 150 in cache, sorted(cache))

    print("\nMLLM memory trim")
    size = 7
    full, trimmed = [], []
    for i in range(60):
        full.append(i)
        trimmed.append(i)
        if len(trimmed) > size + 1:
            del trimmed[1:len(trimmed) - size]
        pick = lambda m: [m[0]] + m[-(size - 1):] if len(m) > size else list(m)  # noqa: E731
        if pick(full) != pick(trimmed):
            check("trimmed list gives the loop the same memory", False, (i, pick(full), pick(trimmed)))
            break
    else:
        check("trimmed list gives the loop the same memory at every step", True)
    check("and stays bounded", len(trimmed) == size + 1, len(trimmed))

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
