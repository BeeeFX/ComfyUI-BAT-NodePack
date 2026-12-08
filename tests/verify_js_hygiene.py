#!/usr/bin/env python
"""
Pack-wide source checks on web/*.js for traps that fail silently.

    $ python tests/verify_js_hygiene.py

Each of these has bitten a BAT or ETC extension at least once, and none of
them throws: the feature just quietly stops working.

* A widget-callback wrapper that swallows what the original callback throws.
  The original is core's or another extension's; `catch (_) {}` hides its
  failure completely. Log it.
* A wrapper with a fixed parameter list. Core calls widget callbacks as
  (value, canvas, node, pos, event) and grows arguments over time; a
  `function (v) { orig.call(this, v) }` wrapper drops the rest without error.
* `graph.links[id]` / `app.graph.links[...]` indexing. Frontend 1.49 moved
  links into a Map behind graph.getLink(id); the object index is a shim that
  will go.
* Reading `input.link`, `output.links` or `canvas.selected_nodes`. Frontend
  1.58 logs a deprecation for each read and the fields are slated to go; use
  the helpers in web/bat_links.js (the only file allowed to fall back to them).

Plain text scanning, no JS engine needed.
"""

import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)

FAILURES = []


def check(name, bad):
    if bad:
        FAILURES.append(name)
        print(f"  FAIL {name}")
        for where in bad[:12]:
            print(f"         {where}")
    else:
        print(f"  ok   {name}")


def main():
    files = sorted(glob.glob(os.path.join(PACK, "web", "**", "*.js"), recursive=True))
    swallow, fixed_arity, links, deprecated = [], [], [], []
    for path in files:
        rel = os.path.relpath(path, PACK)
        lines = open(path, encoding="utf-8").read().split("\n")
        for i, line in enumerate(lines, 1):
            if (re.search(r"(orig|prev)\?*\.(call|apply)\(this[^)]*\);?\s*\}\s*catch\s*(\(\s*\w*\s*\))?\s*\{\s*(/\*[^*]*\*/)?\s*\}", line)
                    or re.search(r"\.callback\?*\.?(call)?\([^)]*\);?\s*\}\s*catch\s*(\(\s*\w*\s*\))?\s*\{\s*\}", line)):
                swallow.append(f"{rel}:{i}: {line.strip()[:100]}")
            if re.search(r"\.callback\s*=\s*function\s*\(v\)\s*\{", line):
                body = " ".join(lines[i - 1:i + 3])
                if re.search(r"orig\?*\.call\(this, v\)", body):
                    fixed_arity.append(f"{rel}:{i}: {line.strip()[:100]}")
            if (re.search(r"\bgraph\.links\??\.?\[", line)
                    and "getLink" not in line):
                links.append(f"{rel}:{i}: {line.strip()[:100]}")
            # graph.links.get(id) is the Map itself, not a deprecated field.
            code = re.sub(r"\bgraph\.links\??\.(get|has)\b", "", line.split("//")[0])
            if (rel != os.path.join("web", "bat_links.js")
                    and not code.lstrip().startswith("*")
                    and re.search(r"\.links?\b(?!\s*\()|\bselected_nodes\b", code)):
                deprecated.append(f"{rel}:{i}: {line.strip()[:100]}")

    print(f"\n{len(files)} files under web/")
    check("no widget-callback wrapper swallows what the original throws", swallow)
    check("widget-callback wrappers forward every argument", fixed_arity)
    check("no graph.links[id] indexing (use graph.getLink)", links)
    check("no input.link / output.links / selected_nodes reads outside bat_links.js", deprecated)

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed")
        return 1
    print("\nall ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
