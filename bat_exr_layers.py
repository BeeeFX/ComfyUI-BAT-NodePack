"""
The two nodes that make 🦇 Loader's `layers` and `cryptomatte` outputs useful.

A multi-layer EXR arrives from the loader as a dict of named tensors. These pull
one out:

  🦇 EXR Layer        a named layer (diffuse, N, depth, …) as image + mask
  🦇 Cryptomatte Matte  a coverage mask for the objects you clicked on

Both publish the names they can see back to the node face over the
``bat-layers`` websocket message, so the name field becomes a dropdown of what
is actually in the file rather than something you have to spell correctly — see
web/bat_exr_layers.js.
"""

import fnmatch
import json
import logging
import re
import struct

import torch

import server

from . import bat_interrupt as _interrupt

logger = logging.getLogger(__name__)

# Layer keys that are bookkeeping rather than picture, hidden from the dropdown.
_HIDDEN_PREFIXES = ("raw_",)


def _publish_names(unique_id, names):
    """Send the available layer names to this node's face."""
    if not unique_id:
        return
    try:
        # To the client that queued the run, not every tab on the server.
        instance = server.PromptServer.instance
        instance.send_sync("bat-layers", {"node": unique_id, "layers": list(names)},
                           getattr(instance, "client_id", None))
    except Exception as exc:                       # headless / API run
        logger.debug("[Bat_ExrLayer] could not publish layer names: %s", exc)


def _parse_points(raw, width, height):
    """A coordinate string from 🦇 Points Editor as [(x, y)] pixel indices.

    Accepts what that node actually emits in either of its modes — a JSON list
    of ``{"x": .., "y": ..}`` — and works out which it is: `normalize=True`
    gives 0..1 fractions, `normalize=False` gives pixels. A normalised
    coordinate is never above 1, so anything over 1.5 anywhere in the list means
    the whole list is in pixels. Guessing beats making the artist keep a toggle
    on the other node in sync with this one.

    Also accepts ``{"positive": [...], "negative": [...]}``, which is the shape
    a single combined field would carry.
    """
    if not raw or not str(raw).strip():
        return []
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("[Bat_Cryptomatte] could not parse points: %r", raw[:80])
        return []
    if isinstance(data, dict):
        data = data.get("positive") or []
    if not isinstance(data, list):
        return []

    pairs = []
    for p in data:
        try:
            if isinstance(p, dict):
                x, y = float(p["x"]), float(p["y"])
            else:
                x, y = float(p[0]), float(p[1])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        pairs.append((x, y))

    normalised = all(abs(x) <= 1.5 and abs(y) <= 1.5 for x, y in pairs) if pairs else True
    out = []
    for x, y in pairs:
        px = int(x * width) if normalised else int(x)
        py = int(y * height) if normalised else int(y)
        out.append((max(0, min(width - 1, px)), max(0, min(height - 1, py))))
    return out


class BatExrLayer:
    """Pull one named layer out of a multi-layer EXR."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layers": ("LAYERS",),
                "layer_name": ("STRING", {
                    "default": "",
                    "tooltip": "Name of the layer to extract. Run once with "
                               "this node connected and the field becomes a "
                               "dropdown of what the file actually contains.",
                }),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    CATEGORY = "BAT/Loader"
    DESCRIPTION = (
        "Extract a named layer (diffuse, normal, depth, position, …) from a "
        "multi-layer EXR loaded by 🦇 Loader. Single-channel layers come back "
        "as both a greyscale image and a mask."
    )
    FUNCTION = "get_layer"

    def get_layer(self, layers, layer_name, unique_id=None):
        layers = layers or {}
        visible = [k for k in layers
                   if not k.startswith(_HIDDEN_PREFIXES) and not k.startswith("crypto")]
        _publish_names(unique_id, visible)

        name = (layer_name or "").strip()
        if not name:
            if not visible:
                raise ValueError(
                    "Bat_ExrLayer: this EXR carries no extractable layers.")
            # A freshly connected node has no name yet; the first real layer is
            # a better answer than an error the artist can only fix by running
            # again.
            name = visible[0]
            logger.info("[Bat_ExrLayer] no layer picked — using %r", name)

        if name not in layers:
            raise KeyError(
                f"Bat_ExrLayer: no layer named {name!r}. This file has: "
                f"{', '.join(sorted(visible)) or '(none)'}")

        layer = layers[name]
        if not isinstance(layer, torch.Tensor):
            raise TypeError(
                f"Bat_ExrLayer: {name!r} is a {type(layer).__name__}, not a "
                "single layer — pick one of its parts instead.")

        # [N,H,W] is a single-channel layer (a mask, depth, an AOV); [N,H,W,C]
        # is a picture.
        if layer.dim() == 3:
            return (layer.unsqueeze(-1).repeat(1, 1, 1, 3), layer)

        # An explicit `<name>_alpha` companion wins over the layer's own fourth
        # channel: bat_exr stores it separately whenever the EXR named it that
        # way, and it is the more specific answer.
        alpha = layers.get(f"{name}_alpha")
        if isinstance(alpha, torch.Tensor):
            mask = alpha if alpha.dim() == 3 else alpha[..., 0]
        elif layer.shape[-1] >= 4:
            mask = layer[..., 3]
        else:
            mask = torch.zeros(layer.shape[:3], dtype=layer.dtype)

        image = layer[..., :3] if layer.shape[-1] >= 3 else layer
        # .contiguous(): both of those are strided VIEWS over the whole layer,
        # so without a copy the 3-channel output keeps the full N-channel buffer
        # alive for as long as anything downstream holds it.
        return (image.contiguous(), mask.contiguous())


def _manifest_ids(metadata, layer):
    """{object name: id float} from a Loader `metadata` JSON, for `layer`.

    Cryptomatte stores each matte's manifest in the EXR header as
    ``cryptomatte/<key>/name`` (e.g. "CryptoObject") and
    ``cryptomatte/<key>/manifest`` (JSON: name -> 8-hex-digit hash). The id in
    the rank channels is that 32-bit hash reinterpreted as a float. A sequence's
    metadata is a list of per-frame headers; the first one is used (the
    manifest is per render, not per frame). Returns {} when there is none.
    """
    if not metadata:
        return {}
    try:
        meta = json.loads(metadata) if isinstance(metadata, str) else metadata
    except (TypeError, ValueError):
        return {}
    if isinstance(meta, list):
        meta = meta[0] if meta else {}
    attrs = {}
    for sub in (meta or {}).get("subimages", []) or []:
        attrs.update(sub.get("extra_attributes") or {})
    base = re.sub(r"\d+$", "", layer or "")
    for key, value in attrs.items():
        m = re.match(r"cryptomatte/([^/]+)/name$", key)
        if not m or str(value) not in (layer, base):
            continue
        raw = attrs.get(f"cryptomatte/{m.group(1)}/manifest")
        try:
            manifest = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except ValueError:
            return {}
        out = {}
        for name, hexid in manifest.items():
            try:
                out[name] = struct.unpack(">f", bytes.fromhex(str(hexid).zfill(8)[-8:]))[0]
            except (ValueError, struct.error):
                continue
        return out
    return {}


def _ids_by_name(names, manifest):
    """(keep ids, drop ids) for a "car*, tree, -tree_03" style name list."""
    keep, drop = set(), set()
    for raw in (names or "").split(","):
        pat = raw.strip()
        if not pat:
            continue
        target = drop if pat.startswith("-") else keep
        pat = pat.lstrip("-").strip()
        hits = [n for n in manifest if fnmatch.fnmatchcase(n, pat)]
        if not hits:
            logger.warning("[Bat_Cryptomatte] no object called %r in the manifest", pat)
        target.update(manifest[n] for n in hits)
    return keep, drop


class BatCryptomatteMatte:
    """Build a coverage mask from the cryptomatte IDs under some points."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cryptomatte": ("CRYPTOMATTE",),
                "layer_name": ("STRING", {
                    "default": "",
                    "tooltip": "Which cryptomatte to read (CryptoObject, "
                               "CryptoMaterial, …). Becomes a dropdown once "
                               "the node has run with a file connected.",
                }),
            },
            "optional": {
                "positive_coords": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Points on objects to KEEP. Wire 🦇 Points "
                               "Editor's positive_coords here.",
                }),
                "negative_coords": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "Points on objects to DROP from the selection.",
                }),
                "pick_frame": ("INT", {
                    "default": 0, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "The frame your points are read on (0 = the first). "
                               "Set it to the frame you clicked on in the Points "
                               "Editor, so an object that only appears later in "
                               "the shot can be picked. The matte then follows "
                               "that object on every frame.",
                }),
                "names": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "car*, -wheel",
                    "tooltip": "Pick objects by name instead of (or as well as) "
                               "clicking, like Nuke: comma-separated, * as a "
                               "wildcard, - in front to leave one out, e.g. "
                               "\"car*, -car_wheel\". Needs the manifest: wire "
                               "🦇 Loader's metadata output into `metadata`.",
                }),
                "metadata": ("STRING", {
                    "default": "", "forceInput": True,
                    "tooltip": "🦇 Loader's metadata output. Only needed for "
                               "`names`: it carries the cryptomatte manifest.",
                }),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rank preview", "mask")
    CATEGORY = "BAT/Loader"
    DESCRIPTION = (
        "Turn clicked points into a cryptomatte coverage mask. A cryptomatte "
        "stores object IDs and their coverage in channel pairs; this reads the "
        "IDs under your positive points, drops the ones under your negative "
        "points, and sums the coverage of what's left across every rank. Feed "
        "it 🦇 Points Editor (with the loader's images as bg_image)."
    )
    FUNCTION = "get_matte"

    def get_matte(self, cryptomatte, layer_name, positive_coords="",
                  negative_coords="", unique_id=None, pick_frame=0, names="",
                  metadata=""):
        cryptomatte = cryptomatte or {}
        layer_names_found = list(cryptomatte.keys())
        _publish_names(unique_id, layer_names_found)
        if not layer_names_found:
            raise ValueError("Bat_Cryptomatte: this EXR carries no layers.")

        name = (layer_name or "").strip()
        if name.startswith("crypto:"):
            name = name[len("crypto:"):]
        if not name:
            name = layer_names_found[0]
            logger.info("[Bat_Cryptomatte] no layer picked — using %r", name)
        if name not in cryptomatte:
            raise KeyError(
                f"Bat_Cryptomatte: no layer named {name!r}. This file has: "
                f"{', '.join(sorted(layer_names_found))}")

        primary = cryptomatte[name]
        if not isinstance(primary, torch.Tensor) or primary.dim() != 4:
            raise TypeError(
                f"Bat_Cryptomatte: {name!r} is not a cryptomatte rank stack.")

        frames, height, width = primary.shape[0], primary.shape[1], primary.shape[2]

        # (id, coverage) channel pairs of every rank, as views: no copy.
        pairs = (self._rank_group(cryptomatte, name, height, width)
                 or self._pairs(primary))

        mask = torch.zeros((frames, height, width), dtype=torch.float32)

        positives = _parse_points(positive_coords, width, height)
        negatives = _parse_points(negative_coords, width, height)
        name_keep, name_drop = set(), set()
        if (names or "").strip():
            manifest = _manifest_ids(metadata, name)
            if not manifest:
                raise ValueError(
                    "Bat_Cryptomatte: `names` needs the cryptomatte manifest. Wire 🦇 "
                    "Loader's metadata output into `metadata` (a manifest kept in a "
                    "separate file is not read).")
            name_keep, name_drop = _ids_by_name(names, manifest)
        if not positives and not name_keep:
            # No selection yet: an empty mask plus the rank preview, so the
            # artist can see what they are clicking on before they click.
            return (self._preview(primary), mask)

        # IDs are picked off ONE frame (pick_frame, the first by default). A
        # cryptomatte ID is stable for the life of an object, so reading it once
        # and applying it to every frame is what makes the matte hold through a
        # shot — re-picking per frame would instead follow whatever happened to
        # be under the cursor. Picking only frame 0 meant an object entering
        # later could never be selected.
        pf = max(0, min(int(pick_frame or 0), frames - 1))

        def ids_at(points):
            found = set()
            for x, y in points:
                for ids, cov in pairs:
                    ident = ids[pf, y, x].item()
                    cover = cov[pf, y, x].item()
                    if ident != 0.0 and cover > 0.0:
                        found.add(ident)
            return found

        target_ids = (ids_at(positives) | name_keep) - (ids_at(negatives) | name_drop)
        if not target_ids:
            logger.info("[Bat_Cryptomatte] no object IDs under those points "
                        "(clicked on empty background?) — the mask is empty")
            return (self._preview(primary), mask)

        # Sum coverage wherever a rank's id channel matches one of the targets.
        # The ids are the same every frame but the pixels they cover are not,
        # so the mask is built per frame — one frame at a time, which keeps the
        # temporaries to a single [H, W] plane. Done batch-wide, every pass
        # allocated four full-batch tensors (full_like, isclose, zeros_like,
        # where): ~830 MB apiece on 100 frames of 2K.
        #
        # One lookup per rank pair against all the targets at once: a loop per
        # target id made a `names` wildcard over a few hundred objects cost
        # frames x ids x ranks full-plane passes — tens of minutes on a shot.
        # A binary search into the sorted targets rather than torch.isin,
        # which past a few dozen elements sorts the whole plane instead:
        # measured 2.2 s vs 0.05 s per 2 frames x 4 pairs of 1080p, 100 ids.
        # EXACT float32 equality: an id is a 32-bit hash reinterpreted as a
        # float, so two objects can sit one ulp apart, and the relative
        # tolerance this used (1e-5 x id, ~100 ulps) merged them. A half EXR
        # cannot store ids anyway (the manifest's would never match), and an
        # id picked off one is the same quantised value on every frame.
        targets = torch.tensor(sorted(target_ids), dtype=torch.float32)
        for f in range(frames):
            # Once per frame: a flag read, and what makes Cancel work here.
            _interrupt.check()
            out = mask[f]
            for ids, cov in pairs:
                x = ids[f].to(torch.float32)
                at = torch.searchsorted(targets, x).clamp_(max=targets.numel() - 1)
                out.addcmul_(cov[f], (targets[at] == x).to(out.dtype))

        mask.clamp_(0.0, 1.0)
        return (self._preview(primary), mask)

    @staticmethod
    def _rank_group(cryptomatte, name, height, width):
        """Every rank belonging to the same cryptomatte as `name`.

        A cryptomatte is written as several RANKS — CryptoObject00,
        CryptoObject01, … — each holding two (id, coverage) channel pairs. A
        pixel covered by several objects spreads across them, so a selection has
        to be read from and summed over the whole group rather than one rank.

        Two details that a plain `startswith(base)` gets wrong on real files:

        * **The un-numbered alias.** Renders carry both ``object`` and
          ``object00``, holding the SAME rank. Summing over both double-counts
          every coverage value. So when numbered ranks exist, only those are
          used; the bare name is the group only when nothing is numbered.

        * **The split fourth channel.** bat_exr stores a 4-channel layer it did
          not recognise as a cryptomatte (this file's ranks are named
          ``object00``, not ``CryptoObject00``) as a 3-channel picture plus a
          separate ``*_alpha``. That drops the second (id, coverage) pair out of
          reach, and with it every object whose rank-1 coverage lives there.
          Rejoining them costs one concat per rank and makes the deeper ranks
          selectable again. They are rejoined as channel PAIRS (views), not by
          concatenating a 4-channel copy of each rank: ~3.3 GB per rank on
          100 frames of 2K, just to read the same values.

        Returns a flat list of ``(ids, coverage)`` [N,H,W] views, rank by rank.
        """
        base = re.match(r"^(.*?)\d*$", name).group(1) or name
        numbered, bare = [], []
        for key in sorted(cryptomatte):
            hit = re.fullmatch(re.escape(base) + r"(\d*)", key)
            if not hit:
                continue
            value = cryptomatte[key]
            if not isinstance(value, torch.Tensor) or value.dim() != 4:
                continue
            if value.shape[1] != height or value.shape[2] != width:
                continue
            alpha = None
            if value.shape[-1] == 3:
                a = cryptomatte.get(f"{key}_alpha")
                if isinstance(a, torch.Tensor) and a.dim() == 3:
                    alpha = a
            rank_pairs = BatCryptomatteMatte._pairs(value, alpha)
            if not rank_pairs:
                continue
            (numbered if hit.group(1) else bare).extend(rank_pairs)
        return numbered or bare

    @staticmethod
    def _pairs(value, alpha=None):
        """A rank's (id, coverage) channel pairs as [N,H,W] views. `alpha` is
        the split fourth channel bat_exr stores beside a 3-channel picture."""
        chans = [value[..., i] for i in range(value.shape[-1])]
        if alpha is not None:
            chans.append(alpha)
        return [(chans[i], chans[i + 1]) for i in range(0, len(chans) - 1, 2)]

    @staticmethod
    def _preview(rank):
        """The rank stack as something displayable — its first three channels.

        These are raw ID/coverage values, not colour, so it looks like noise.
        That is the point: it is a map of which object is where, which is what
        you aim at.
        """
        if rank.shape[-1] >= 3:
            return rank[..., :3].contiguous()
        return rank[..., :1].repeat(1, 1, 1, 3)
