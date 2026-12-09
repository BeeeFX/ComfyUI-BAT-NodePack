import logging

import torch
import torch.nn.functional as F

from .bat_masks import as_mask_batch

logger = logging.getLogger("[Bat_VaceBatchTool]")
_warned_plate_no_mask = False


def _note_plate_without_mask():
    """Say once per session why a mask-less plate is no longer greyed out."""
    global _warned_plate_no_mask
    if _warned_plate_no_mask:
        return
    _warned_plate_no_mask = True
    logger.info("plate_image has no plate_mask: the plate is kept as-is "
                "(mask 1, not premultiplied). Wire a plate_mask to choose "
                "what is regenerated.")


class _AnyType(str):
    def __ne__(self, other):
        return False


_ANY = _AnyType("*")


class _FlexibleOptional(dict):
    """Optional input dict that accepts any unknown keys, returning a permissive
    type. Lets the frontend (JS) add image_N / mask_N / index_N inputs that
    ComfyUI's executor will route to **kwargs on the Python side.
    """

    def __init__(self, base=None):
        super().__init__()
        if base:
            for k, v in base.items():
                self[k] = v

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        if super().__contains__(key):
            return super().__getitem__(key)
        return (_ANY,)


def _hw(t, is_mask):
    """(H, W) of an IMAGE (N,H,W,C) or a MASK ((H,W) or (N,H,W))."""
    if is_mask:
        t = as_mask_batch(t)
        return int(t.shape[-2]), int(t.shape[-1])
    return int(t.shape[1]), int(t.shape[2])


def _warn_if_stretched(name, t, is_mask, H, W):
    """Inputs are resized to the batch size, aspect included: say so when that
    distorts one (more than 1 %), instead of stretching it silently."""
    if t is None:
        return
    h, w = _hw(t, is_mask)
    if h and w and abs((w / h) / (W / H) - 1.0) > 0.01:
        logger.warning("%s is %dx%d but the batch is %dx%d: it is stretched to fit "
                       "(the batch size comes from the first image connected).", name, w, h, W, H)


def _resize_image(t, H, W):
    # t: [N, H, W, C]
    if t.shape[1] == H and t.shape[2] == W:
        return t
    tt = t.permute(0, 3, 1, 2)
    tt = F.interpolate(tt, size=(H, W), mode="bilinear", align_corners=False)
    return tt.permute(0, 2, 3, 1).contiguous()


def _resize_mask(t, H, W):
    # Any MASK shape; a 4-D one used to reach F.interpolate as 5-D.
    t = as_mask_batch(t)
    if t.shape[-2] == H and t.shape[-1] == W:
        return t
    tt = t.unsqueeze(1)
    tt = F.interpolate(tt, size=(H, W), mode="bilinear", align_corners=False)
    return tt.squeeze(1).contiguous()


class VaceBatchTool:
    @classmethod
    def INPUT_TYPES(cls):
        base_optional = {
            "plate_image": ("IMAGE",),
            "plate_mask": ("MASK",),
            "start_image": ("IMAGE",),
            "start_mask": ("MASK",),
            "end_image": ("IMAGE",),
            "end_mask": ("MASK",),
        }
        return {
            "required": {
                "num_frames": ("INT", {"default": 81, "min": 0, "max": 100000,
                                       "tooltip": "How many frames the batch has.\nSet it to 0 to match the plate: the batch then takes plate_image's length (or plate_mask's, if no plate_image is connected)."}),
                "premultiply": ("BOOLEAN", {"default": True}),
                "fill_color": ("INT", {"default": 127, "min": 0, "max": 255}),
            },
            "optional": _FlexibleOptional(base_optional),
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "masks")
    FUNCTION = "build"
    CATEGORY = "BAT/WAN"
    DESCRIPTION = "Batch builder for VACE (Video Authoring Compositor) workflows. Composes per-frame image / mask / control inputs into a single stacked batch with optional fill colour and premultiplication."

    def build(self, num_frames, premultiply, fill_color, **kwargs):
        plate_image = kwargs.get("plate_image")
        plate_mask = kwargs.get("plate_mask")
        start_image = kwargs.get("start_image")
        start_mask = kwargs.get("start_mask")
        end_image = kwargs.get("end_image")
        end_mask = kwargs.get("end_mask")

        # Collect dynamic keyframes (image_N, mask_N, index_N)
        keyframes = []
        i = 1
        while True:
            img_key = f"image_{i}"
            mask_key = f"mask_{i}"
            idx_key = f"index_{i}"
            if img_key not in kwargs and mask_key not in kwargs and idx_key not in kwargs:
                break
            kf_img = kwargs.get(img_key)
            kf_mask = kwargs.get(mask_key)
            kf_idx_raw = kwargs.get(idx_key, 0)
            if kf_img is not None or kf_mask is not None:
                try:
                    kf_idx = int(kf_idx_raw)
                except (TypeError, ValueError):
                    kf_idx = 0
                keyframes.append((kf_idx, kf_img, kf_mask, True))
            i += 1
            if i > 4096:
                break

        if num_frames == 0:
            plate = plate_image if plate_image is not None else plate_mask
            if plate is None:
                raise ValueError("Bat_VaceBatchTool: num_frames 0 means the plate's length, "
                                 "but no plate_image or plate_mask is connected.")
            num_frames = 1 if plate.ndim == 2 else int(plate.shape[0])

        # Start/end frames as keyframes (applied last so they win on collision)
        # (start/end stay single frames — their first frame — as they always
        # were; only the image_N keyframes place a whole clip.)
        if start_image is not None or start_mask is not None:
            keyframes.append((0, start_image, start_mask, False))
        if end_image is not None or end_mask is not None:
            keyframes.append((max(0, num_frames - 1), end_image, end_mask, False))

        # Determine target H, W from the first available image/mask
        H = W = None
        for cand in (plate_image, start_image, end_image, *(kf[1] for kf in keyframes)):
            if cand is not None:
                H, W = int(cand.shape[1]), int(cand.shape[2])
                break
        if H is None:
            for cand in (plate_mask, start_mask, end_mask, *(kf[2] for kf in keyframes)):
                if cand is not None:
                    if cand.ndim == 2:
                        H, W = int(cand.shape[0]), int(cand.shape[1])
                    else:
                        H, W = int(cand.shape[-2]), int(cand.shape[-1])
                    break
        if H is None:
            H, W = 512, 512

        for name, t, is_mask in (("plate_image", plate_image, False), ("plate_mask", plate_mask, True),
                                 ("start_image", start_image, False), ("start_mask", start_mask, True),
                                 ("end_image", end_image, False), ("end_mask", end_mask, True)):
            _warn_if_stretched(name, t, is_mask, H, W)
        for key, t in kwargs.items():
            if (key.startswith("image_") or key.startswith("mask_")) and key.split("_", 1)[1].isdigit():
                _warn_if_stretched(key, t, key.startswith("mask_"), H, W)

        fc = float(fill_color) / 255.0

        images = torch.full((num_frames, H, W, 3), fc, dtype=torch.float32)
        masks = torch.ones((num_frames, H, W), dtype=torch.float32)
        # Frames whose mask is only the all-ones default under a plate that
        # came without a mask. premultiply skips them: it used to grey the
        # whole plate out, so wiring a plate alone produced a batch with none
        # of it left. The mask stays 1 (generate), the pixels stay the plate.
        keep_plate = torch.zeros((num_frames,), dtype=torch.bool)

        # Plate: fill base sequence; hold last frame if plate is shorter
        if plate_image is not None:
            p = _resize_image(plate_image, H, W)[..., :3].to(images.dtype).cpu()
            n = min(p.shape[0], num_frames)
            images[:n] = p[:n]
            if p.shape[0] < num_frames:
                images[p.shape[0]:] = p[-1:]
            if plate_mask is None:
                keep_plate[:] = True
                _note_plate_without_mask()
        if plate_mask is not None:
            pm = _resize_mask(plate_mask, H, W).to(masks.dtype).cpu()
            n = min(pm.shape[0], num_frames)
            masks[:n] = pm[:n]
            if pm.shape[0] < num_frames:
                masks[pm.shape[0]:] = pm[-1:]

        # Apply keyframes (index out of range is silently skipped). A
        # multi-frame image_N input is a clip: it fills idx, idx+1, … (clipped
        # at num_frames) — it used to land only its first frame on idx and
        # drop the rest. Only the frames that land are resized.
        for (idx, kf_img, kf_mask, as_clip) in keyframes:
            if idx < 0 or idx >= num_frames:
                continue
            take = (num_frames - idx) if as_clip else 1
            if kf_img is not None:
                k = _resize_image(kf_img[:take], H, W)[..., :3].to(images.dtype).cpu()
                images[idx:idx + k.shape[0]] = k
            if kf_mask is not None:
                km = kf_mask.unsqueeze(0) if kf_mask.ndim == 2 else kf_mask
                km = _resize_mask(km[:take], H, W).to(masks.dtype).cpu()
                masks[idx:idx + km.shape[0]] = km
                keep_plate[idx:idx + km.shape[0]] = False
            elif kf_img is not None:
                # Image given without a mask → preserve frame (black mask).
                #
                # This `else` used to hang off `if kf_mask is not None` alone, so
                # a keyframe that supplied ONLY a mask (no image) also fell in
                # here and had the mask it just set overwritten with zeros.
                # Now it only fires for the image-without-mask case the comment
                # describes.
                masks[idx:idx + k.shape[0]] = 0.0

        if premultiply:
            m = masks.unsqueeze(-1).clamp(0.0, 1.0)
            m[keep_plate] = 0.0
            # In place, a few frames at a time: `images` is this node's own
            # buffer, and the one-line form made three full-batch temporaries
            # (~4x the batch at peak). Same arithmetic, same result.
            for s in range(0, images.shape[0], 16):
                ms = m[s:s + 16]
                images[s:s + 16] = images[s:s + 16] * (1.0 - ms) + fc * ms

        return (images, masks)
