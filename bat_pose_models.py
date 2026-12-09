"""
Weights for 🦇 Pose: where they live, where they come from, and the download.

The same contract as ``bat_lines_models``: every file is pinned to a URL and a
sha256, and nothing is moved into the models folder unless its hash matches.
The OpenMMLab models are published as zips (an mmdeploy SDK bundle), so for
those the zip's own sha256 is checked first, its ``end2end.onnx`` member is
extracted under the name below, and the extracted file is checked again.

The files live in their own ``pose`` model folder (``models/pose/`` plus any
``pose:`` entry in extra_model_paths.yaml), one subfolder per upstream project,
so a licence row in the folder's LICENSES.md names exactly one project:

    pose/dwpose/dw-ll_ucoco_384.onnx                 DWPose-L, 133 whole-body points
    pose/yolox/yolox_l.onnx                          person + animal detector (COCO-80)
    pose/rtmw/rtmw-dw-x-l_simcc-cocktail14_...onnx   RTMW-l*, 133 whole-body points
    pose/rtmpose/rtmpose-x_simcc-body7_...onnx       RTMPose-x, 17 body points
    pose/rtmpose_animal/rtmpose-m_simcc-ap10k_...onnx  RTMPose-m, 17 AP-10K points

Licences (weights): all Apache-2.0. The animal model's training data, AP-10K,
is CC BY 4.0 and must be credited (see the README and models/pose/LICENSES.md).

In production the files are placed by hand by RnD and ``auto_download`` never
has to fire; on a personal install it fetches what a model needs on first use.
"""

import hashlib
import logging
import os
import threading
import time
import urllib.request
import zipfile

from .bat_downloads import downloads_allowed, refused, safe_targets

logger = logging.getLogger("[Bat_Pose]")

FOLDER = "pose"

_MMPOSE = "https://download.openmmlab.com/mmpose/v1/projects/"

# key -> where the file goes, where it comes from, and what it must hash to.
# `sha256`/`size` are the installed .onnx; `zip_sha256`/`zip_size` the archive
# the URL serves, when it serves one.
MODELS = {
    "dwpose": {
        "path": "dwpose/dw-ll_ucoco_384.onnx",
        "url": "https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx",
        "sha256": "724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843",
        "size": 134_399_116,
        "licence": "Apache-2.0",
        "project": "https://huggingface.co/yzd-v/DWPose",
    },
    "yolox": {
        "path": "yolox/yolox_l.onnx",
        "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx",
        "sha256": "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411",
        "size": 216_746_733,
        "licence": "Apache-2.0",
        "project": "https://github.com/Megvii-BaseDetection/YOLOX",
    },
    "rtmw": {
        "path": "rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx",
        "url": _MMPOSE + "rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip",
        "zip_sha256": "a87e1af41a0a067776dba7d46e1c21c8f6e9f18e247e0e606718dd1f31e96ffd",
        "zip_size": 213_433_855,
        "sha256": "bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054",
        "size": 229_320_930,
        "licence": "Apache-2.0",
        "project": "https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose",
    },
    "rtmpose": {
        "path": "rtmpose/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.onnx",
        "url": _MMPOSE + ("rtmposev1/onnx_sdk/"
                          "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip"),
        "zip_sha256": "1174dd5ccf780501835017eb7376a93fc202238457549a8af8f6aa6d44ae548a",
        "zip_size": 184_294_200,
        "sha256": "df0c0fa91e9870b1515dcaff741fd76cc753dcfb12786862f61b243bae81cd52",
        "size": 197_660_326,
        "licence": "Apache-2.0",
        "project": "https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose",
    },
    "rtmpose_animal": {
        "path": "rtmpose_animal/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.onnx",
        "url": _MMPOSE + ("rtmposev1/onnx_sdk/"
                          "rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip"),
        "zip_sha256": "2d75445331cf2f21d6e164430f96ffa765cd874872965ae1736932dda03987f0",
        "zip_size": 50_709_303,
        "sha256": "1cfd1c86e0d9e5d5f95178bcd95ee9a4e8386a624cd3c57519f27ff58cac7f28",
        "size": 54_478_120,
        "licence": "Apache-2.0 (weights) + CC BY 4.0 (AP-10K data, credit required)",
        "project": "https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose",
    },
}

# The one member of an OpenMMLab SDK zip we keep (at the root or one folder down).
ZIP_MEMBER = "end2end.onnx"

try:
    import folder_paths
except ImportError:          # tests, or the module imported outside ComfyUI
    folder_paths = None


def _register_folder():
    """Make ``pose`` a known model folder type, keeping any existing entries."""
    if folder_paths is None:
        return
    try:
        target = os.path.join(folder_paths.models_dir, FOLDER)
        if FOLDER in folder_paths.folder_names_and_paths:
            folder_paths.add_model_folder_path(FOLDER, target)
        else:
            folder_paths.folder_names_and_paths[FOLDER] = ([target], {".onnx"})
    except Exception as e:  # never let this take the pack down at import
        logger.warning("could not register the models/%s folder: %s", FOLDER, e)


_register_folder()


def search_dirs():
    """Every configured ``pose`` folder, in ComfyUI's priority order."""
    dirs = []
    if folder_paths is not None:
        try:
            dirs = list(folder_paths.get_folder_paths(FOLDER))
        except KeyError:
            dirs = []
        default = os.path.join(folder_paths.models_dir, FOLDER)
        if default not in dirs:
            dirs.append(default)
    return dirs


def find(key, dirs=None):
    """Path of an already-present weight file, or None."""
    rel = MODELS[key]["path"]
    for d in (search_dirs() if dirs is None else dirs):
        p = os.path.join(d, rel)
        if os.path.isfile(p):
            return p
    return None


def _target_dir(dirs):
    """First ``pose`` folder we can write into, creating it if needed."""
    for d in dirs:
        try:
            os.makedirs(d, exist_ok=True)
            if os.access(d, os.W_OK):
                return d
        except OSError:
            continue
    return None


def manual_instructions(key, dirs=None):
    m = MODELS[key]
    dirs = search_dirs() if dirs is None else dirs
    safe = safe_targets(dirs)
    where = (safe or dirs or ["models/pose"])[0]
    if "zip_sha256" in m:
        how = (f"Download it by hand instead:\n"
               f"  {m['url']}\n"
               f"(a zip, sha256 {m['zip_sha256']}), take its {ZIP_MEMBER} and save it as\n"
               f"  {os.path.join(where, m['path'])}\n")
    else:
        how = (f"Download it by hand instead:\n"
               f"  {m['url']}\n"
               f"and save it as\n"
               f"  {os.path.join(where, m['path'])}\n")
    return how + (f"(sha256 {m['sha256']}, {m['size']:,} bytes; licence {m['licence']}, "
                  f"{m['project']}).")


_DOWNLOAD_LOCK = threading.Lock()


def ensure(key, auto_download=True, dirs=None, _urlopen=None):
    """Path of the weights for `key`, downloading them first if allowed.

    Serialised on a module lock so the node and the live preview can't race each
    other into the same file. `_urlopen` is for the tests.
    """
    dirs = search_dirs() if dirs is None else list(dirs)
    found = find(key, dirs)
    if found:
        return found
    if not auto_download:
        raise RuntimeError(
            f"🦇 Pose: the weights for this model are not installed and "
            f"auto_download is off.\n" + manual_instructions(key, dirs))

    if not downloads_allowed():
        raise RuntimeError(refused("🦇 Pose", "the weights for this model aren't installed") + manual_instructions(key, dirs))

    with _DOWNLOAD_LOCK:
        found = find(key, dirs)          # another thread may have finished
        if found:
            return found
        # Never into the ComfyUI install or this pack (bat_downloads).
        target = _target_dir(safe_targets(dirs))
        if target is None:
            raise RuntimeError(
                "🦇 Pose: no writable 'pose' model folder outside the ComfyUI "
                "install to download into.\n"
                + manual_instructions(key, dirs))
        return _download(key, target, _urlopen or urllib.request.urlopen)


def _fetch(url, part, urlopen):
    """Stream `url` into `part`; returns (sha256, bytes)."""
    h = hashlib.sha256()
    got = 0
    req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-BAT-NodePack"})
    with urlopen(req, timeout=60) as r, open(part, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            h.update(chunk)
            got += len(chunk)
    return h.hexdigest(), got


def _zip_member(zf):
    """The archive's one ``end2end.onnx`` (root or one folder down)."""
    hits = [i for i in zf.infolist()
            if not i.is_dir() and os.path.basename(i.filename) == ZIP_MEMBER
            and i.filename.count("/") <= 1]
    if len(hits) != 1:
        raise RuntimeError(f"expected one {ZIP_MEMBER} in the archive, found {len(hits)}")
    return hits[0]


def _extract(zip_path, member_part):
    """Copy the zip's end2end.onnx to `member_part`; returns (sha256, bytes).
    The member is read by its info record and written to a path we chose, so a
    hostile member name can never pick where it lands."""
    h = hashlib.sha256()
    got = 0
    with zipfile.ZipFile(zip_path) as zf:
        info = _zip_member(zf)
        with zf.open(info) as src, open(member_part, "wb") as dst:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                dst.write(chunk)
                h.update(chunk)
                got += len(chunk)
    return h.hexdigest(), got


def _download(key, target, urlopen):
    m = MODELS[key]
    root = os.path.realpath(target)
    dest = os.path.realpath(os.path.join(root, m["path"]))
    # The relative paths are constants above, but a check is cheaper than an
    # argument: nothing this module writes may land outside the pose folder.
    if os.path.commonpath([root, dest]) != root:
        raise RuntimeError(f"🦇 Pose: refusing to write outside {root}: {dest}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tag = f"part-{os.getpid()}-{threading.get_ident()}"
    is_zip = "zip_sha256" in m
    part = f"{dest}.{tag}"
    zpart = f"{dest}.zip.{tag}"
    size = m.get("zip_size", m["size"])

    logger.info("downloading %s (%.1f MB) from %s", m["path"], size / 1e6, m["url"])
    print(f"[🦇 Pose] downloading {m['path']} ({size / 1e6:.1f} MB) into {root} — one-off")
    t0 = time.time()
    try:
        if is_zip:
            digest, got = _fetch(m["url"], zpart, urlopen)
            if digest != m["zip_sha256"]:
                raise RuntimeError(
                    f"🦇 Pose: {os.path.basename(m['url'])} downloaded with the wrong "
                    f"checksum (got {digest}, {got:,} bytes; expected {m['zip_sha256']}, "
                    f"{m['zip_size']:,} bytes). Nothing was installed.")
            try:
                digest, got = _extract(zpart, part)
            except zipfile.BadZipFile as e:
                raise RuntimeError(f"🦇 Pose: the archive is not a valid zip ({e}).") from e
        else:
            digest, got = _fetch(m["url"], part, urlopen)
        if digest != m["sha256"]:
            raise RuntimeError(
                f"🦇 Pose: {m['path']} {'extracted' if is_zip else 'downloaded'} with the "
                f"wrong checksum (got {digest}, {got:,} bytes; expected {m['sha256']}, "
                f"{m['size']:,} bytes). Nothing was installed.")
        os.replace(part, dest)
    except Exception as e:
        if isinstance(e, RuntimeError):
            err = RuntimeError(f"{e}\n" + manual_instructions(key, [target]))
        else:
            err = RuntimeError(f"🦇 Pose: downloading {m['path']} failed: {e}\n"
                               + manual_instructions(key, [target]))
        raise err from e
    finally:
        for p in (part, zpart):
            try:
                os.remove(p)
            except OSError:
                pass
    print(f"[🦇 Pose] {m['path']} ok ({got / 1e6:.1f} MB in {time.time() - t0:.0f}s)")
    return dest
