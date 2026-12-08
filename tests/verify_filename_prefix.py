#!/usr/bin/env python
"""
Checks for 🦇 Filename Prefix (bat_filename_prefix.py). CPU only, no ComfyUI.

The node's promise is "never silently rewrite the user's text": a bad segment
raises an error naming it instead of being cleaned up. Each rule here is one
that would otherwise write files somewhere unexpected: an empty level, a
character Windows or a share refuses, a `/` inside a value that invents a
folder, a ":" separator (an NTFS alternate data stream), or a ".." level that
climbs out of the output folder.

    python tests/verify_filename_prefix.py
"""

import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


def load():
    spec = importlib.util.spec_from_file_location("bat_filename_prefix", os.path.join(PACK, "bat_filename_prefix.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def raises(fn, *args, contains=""):
    try:
        fn(*args)
    except ValueError as e:
        return contains in str(e)
    return False


def name(value, sep="/", label=None):
    return {"kind": "name", "value": value, "separator": sep, "label": label or value}


def version(value, prefix="v", pad=3, sep="_"):
    return {"kind": "version", "value": value, "prefix": prefix, "pad": pad, "separator": sep, "label": "ver"}


def main():
    m = load()
    build = m.build_prefix

    print("\njoining")
    check("names join with their separators",
          build([name("MyShow"), name("SH010"), version(1, sep="/"), name("render", sep="_")]) == "MyShow/SH010/v001_render",
          build([name("MyShow"), name("SH010"), version(1, sep="/"), name("render", sep="_")]))
    check("the first segment's separator is ignored", build([name("A", sep="___"), name("B")]) == "A/B")
    check("version prefix and pad", build([version(7, prefix="take", pad=4)]) == "take0007")
    check("a negative pad counts as 0", build([version(12, pad=-2)]) == "v12")
    check("a version past its pad keeps every digit", build([version(12345, pad=3)]) == "v12345")
    check("a version number given as a string", build([version("42")]) == "v042")
    check("dots inside a name are fine", build([name("plate.v2"), name(".hidden")]) == "plate.v2/.hidden")

    print("\nrefused, with the segment named")
    check("no segments", raises(build, [], contains="no segments defined"))
    check("an empty segment", raises(build, [name("A"), name("  ", label="shot")], contains="segment 2 ('shot') is empty"))
    check("leading/trailing whitespace", raises(build, [name(" A")], contains="leading/trailing whitespace"))
    for ch in '<>:"|?*':
        check(f"illegal character {ch!r} in a value", raises(build, [name(f"a{ch}b")], contains="illegal character"))
    check("a '/' inside a value", raises(build, [name("a/b")], contains="path separator"))
    check("a '\\' inside a value", raises(build, [name("a\\b")], contains="path separator"))
    check("a ':' separator (NTFS alternate data stream)", raises(build, [name("A"), name("B", sep=":")], contains="separator ':'"))
    check("a '..' level as a value", raises(build, [name("A"), name("..")], contains="'..' folder level"))
    check("a '..' level built from a separator", raises(build, [name("A"), name("B", sep="/../")], contains="'..' folder level"))
    check("'..' as part of a name is fine", build([name("a..b")]) == "a..b")
    check("a non-integer version", raises(build, [version("v1")], contains="non-integer"))

    print("\nthe node")
    node = m.BatFilenamePrefix()
    segs = json.dumps([name("Show"), version(3, sep="/")])
    check("build() reads the hidden JSON", node.build(segs) == ("Show/v003",))
    check("corrupt JSON is an error, not an empty prefix", raises(node.build, "{nope", contains="corrupt segment data"))
    check("JSON that isn't a list is an error", raises(node.build, '{"a": 1}', contains="not a list"))
    check("an empty widget is the 'no segments' error", raises(node.build, "", contains="no segments defined"))
    check("IS_CHANGED is the JSON itself (same text, cached)", m.BatFilenamePrefix.IS_CHANGED(segs) == segs)

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
