"""
Whether BAT may download model weights, and where it may put them.

Studio rule (9 Dec 2026 audit): **off by default, never into an install.**

- Nothing downloads unless ``BAT_ALLOW_DOWNLOADS`` is set (1/true/yes/on) in
  the session's environment. A node's own ``auto_download`` switch is still
  needed on top; with the variable unset the node stops with a message saying
  which file to put where.
- A download never lands inside the ComfyUI install or this pack, even when
  that folder is the first writable one: in a released ``comfy`` package
  ``models/`` is part of the release. Weights belong in the shared library
  (``/software/ml/models`` through ``extra_model_paths``).
"""

import os

ENV = "BAT_ALLOW_DOWNLOADS"


def downloads_allowed():
    return os.environ.get(ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _install_roots():
    roots = [os.path.dirname(os.path.realpath(__file__))]       # this pack
    try:
        import folder_paths
        roots.append(os.path.realpath(folder_paths.base_path))  # ComfyUI itself
    except Exception:
        pass
    return roots


def safe_targets(dirs):
    """`dirs` minus any whose real path is inside the ComfyUI install or this
    pack. A models/ that is a link to the shared library resolves outside the
    install, so it stays."""
    roots = _install_roots()
    out = []
    for d in dirs:
        real = os.path.realpath(d)
        if any(real == r or real.startswith(r + os.sep) for r in roots):
            continue
        out.append(d)
    return out


def refused(node, missing):
    """The first lines of the message when auto_download is on but the studio
    doesn't allow downloads (`missing`: "the weights for this filter aren't
    installed"); callers append where to put the file."""
    return (f"{node}: {missing}, and BAT downloads are off in this session "
            f"({ENV} isn't set), so auto_download can't fetch them. Ask RnD to "
            f"install them, or put them there by hand.\n")
