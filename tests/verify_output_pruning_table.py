#!/usr/bin/env python
"""
Every output a node skips building must be in bat_prompt_hooks' table.

A node may skip an unwired output (`output_wanted(prompt, n)` is False) and
return a 1x1 stub for it. That is only safe when slot n is in
`_PRUNED_GROUPS` for that node: the table is what puts "which of these slots
are wired" into the cache key. A slot missing from it means wiring that
output later is a cache hit, and the new consumer gets the stub with no error.
That happened to Despill's `spill_map` (slot 3).

This scans the source for literal `output_wanted(prompt, N)` calls and checks
each slot against the node classes the module defines. A module that starts
calling output_wanted must be added to MODULE_NODES below, so the check can't
be skipped by accident.

    python tests/verify_output_pruning_table.py
"""

import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)

#: module -> the node keys whose outputs that module's calls decide.
MODULE_NODES = {
    "bat_crop.py": ["Bat_Crop", "Bat_AnimatedCrop"],
    "bat_despill.py": ["Bat_Despill"],
    "bat_merge_mattes.py": ["Bat_MergeMattes"],
    "bat_wan_batch_format.py": ["Bat_BatchFormat", "Bat_WanBatchFormat"],
}

_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        _failures.append(label)


def pruned_groups():
    """_PRUNED_GROUPS read from the source (no ComfyUI import needed)."""
    tree = ast.parse(open(os.path.join(PACK, "bat_prompt_hooks.py"), encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_PRUNED_GROUPS" for t in node.targets):
            # The HDR entry is a generator expression; evaluate with no builtins
            # beyond range/tuple, which is all the table uses.
            return eval(compile(ast.Expression(node.value), "table", "eval"),
                        {"__builtins__": {}, "range": range, "tuple": tuple})
    raise AssertionError("_PRUNED_GROUPS not found")


def literal_slots(src):
    """Slots passed as literals: output_wanted(prompt, 3) and
    `output_wanted(prompt, slot) for slot in (1, 2, 3)`."""
    slots = {int(m) for m in re.findall(r"output_wanted\(\s*prompt\s*,\s*(\d+)\s*\)", src)}
    for tup in re.findall(r"output_wanted\(\s*prompt\s*,\s*(\w+)\s*\)\s*for\s+\1\s+in\s+\(([^)]*)\)", src):
        slots |= {int(x) for x in re.findall(r"\d+", tup[1])}
    return slots


def main():
    table = pruned_groups()
    print("output_wanted slots vs bat_prompt_hooks._PRUNED_GROUPS")
    callers = set()
    for name in sorted(os.listdir(PACK)):
        if not name.endswith(".py") or name == "bat_prompt_hooks.py":
            continue
        src = open(os.path.join(PACK, name), encoding="utf-8").read()
        slots = literal_slots(src)
        if not slots:
            continue
        callers.add(name)
        check(f"{name} is listed in MODULE_NODES", name in MODULE_NODES, sorted(slots))
        for key in MODULE_NODES.get(name, []):
            covered = {s for group in table.get(key, ()) for s in group}
            missing = sorted(slots - covered)
            check(f"{key}: slots {sorted(slots)} all in the table", not missing,
                  f"missing {missing}")
    check("every MODULE_NODES entry still calls output_wanted",
          set(MODULE_NODES) <= callers, sorted(set(MODULE_NODES) - callers))
    # The bug this guards against, by name.
    check("Despill's spill_map (slot 3) is in the table",
          any(3 in g for g in table.get("Bat_Despill", ())))
    if _failures:
        print(f"\nFAILED {len(_failures)}: {_failures}")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
