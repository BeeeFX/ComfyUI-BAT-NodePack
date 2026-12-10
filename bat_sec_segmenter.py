"""
Bat SeC Segmenter — SeC video object segmentation with the points editor built in.
=================================================================================

One node instead of three. Replaces the SeC Model Loader + SeC Video
Segmentation + BAT Points Editor chain: click the object on the annotation
frame, get a tracked mask for the whole batch.

Exposed controls are deliberately minimal — the points editor canvas,
``frame_index_select``, ``auto_unload_model`` and the display-only
``mask_preview``. Everything else defaults to
the values in ``bat_sec_advanced.DEFAULTS`` and is only reachable by wiring a
``🦇 SeC Advanced Params`` node into the ``advanced`` input.

The editor's positive points, negative points AND bbox all feed SeC as prompts
(shift+click, shift+right-click, ctrl+drag respectively).

Widget layout note: the seven editor plumbing widgets have to keep their exact
upstream names — ``points_store``, ``coordinates``, ``neg_coordinates``,
``bbox_store``, ``bboxes``, ``width``, ``height`` — because the point canvas
(``web/bat_point_canvas.js``, shared with 🦇 Points Editor) reads and writes
them by name, and saved workflows hold them. The JS hides all of them behind
the canvas. See ``web/bat_sec_segmenter.js``.
"""

import base64
import logging
from io import BytesIO

from PIL import Image

from . import bat_sec_advanced as adv
from . import bat_sec_runtime as rt
from .bat_ui_ref import stash_ui

logger = logging.getLogger(__name__)

# Preview strip pushed back to the editor after a run, so scrubbing
# frame_index_select re-previews without re-running a multi-minute
# segmentation. Same shape and budget as Bat_Roto's strip.
PREVIEW_MAX_FRAMES = 240
PREVIEW_MAX_DIM = 720
PREVIEW_JPEG_QUALITY = 78


class BatSecSegmenter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE", {
                    "tooltip": "The clip to segment, as a frame batch.",
                }),

                # ── points editor plumbing (hidden by the JS) ──────────────
                "points_store": ("STRING", {"multiline": False, "advanced": True}),
                "coordinates": ("STRING", {"multiline": False, "socketless": True, "advanced": True}),
                "neg_coordinates": ("STRING", {"multiline": False, "socketless": True, "advanced": True}),
                "bbox_store": ("STRING", {"multiline": False, "advanced": True}),
                "bboxes": ("STRING", {"multiline": False, "socketless": True, "advanced": True}),
                "width": ("INT", {"default": 512, "min": 8, "max": 16384, "step": 1, "advanced": True}),
                "height": ("INT", {"default": 512, "min": 8, "max": 16384, "step": 1, "advanced": True}),

                # ── the two controls that matter ───────────────────────────
                "frame_index_select": ("INT", {
                    "default": 0, "min": 0, "max": 999999,
                    "tooltip": "Which frame you place the points on. The editor preview jumps to "
                               "this frame, and tracking spreads out from it through the rest of "
                               "the clip.",
                }),
                "auto_unload_model": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Free the 4B model after each run. Leave on unless you're "
                               "iterating — off keeps it loaded so the next run skips the "
                               "~30s build. ComfyUI can still move it to RAM when another "
                               "model needs the VRAM, and 'Unload models' frees the VRAM.",
                }),
                # Appended rather than slotted next to frame_index_select: ComfyUI
                # stores widget values as a positional array, so inserting in the
                # middle would shift every saved workflow's values by one.
                "mask_preview": (rt.MASK_PREVIEW_MODES, {
                    "default": rt.MASK_PREVIEW_DEFAULT,
                    "tooltip": "How the 'preview' output draws the mask over the clip. Solid "
                               "replaces the masked pixels; the 50% variants let you see the "
                               "image through the tint, which is what you want for checking "
                               "edges. Display only — never affects the 'masks' output.",
                }),
            },
            # Socket order follows this dict (required first, then optional), and
            # every entry above except `frames` renders as a widget rather than a
            # socket — so these two land as sockets 2 and 3 under `frames`.
            "optional": {
                "input_mask": ("MASK", {
                    "tooltip": "Optional mask to seed the object instead of clicking it, applied "
                               "on the selected frame. Positive points inside it (or a bbox) "
                               "override it; positive points outside it are dropped, and with "
                               "none left the mask alone is used.",
                }),
                "advanced": ("SEC_ADVANCED", {
                    "tooltip": "Optional 🦇 SeC Advanced Params node. Unconnected = defaults.",
                }),
            },
            # Only PROMPT (never UNIQUE_ID, which would key the cache on the
            # node id): tells the node whether `preview` is read.
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("masks", "preview")
    FUNCTION = "segment"
    CATEGORY = "BAT/Segmentation"
    TITLE = "🦇 SeC Segmenter"
    DESCRIPTION = """
## SeC video object segmentation, all in one node

Concept-driven tracking — a vision-language model works out *what* the object
is, so it survives occlusion, motion blur and hard cuts far better than pure
feature matching.

**Shift + click** — add a positive point (the object)
**Shift + right click** — add a negative point (not the object)
**Right click a point** — delete it
**Ctrl + drag** — draw a bounding box
**Right click the bbox** — delete it

The `preview` output composites the tracked mask back over the clip so you can
eyeball the result — set the look with `mask_preview`.

Drop or paste an image onto the node to set the reference plate manually;
otherwise the preview follows `frame_index_select` from the connected clip.
No picture in the editor? Run once without points: the node stops straight
away (before loading the model) and sends the clip to the editor, so you can
click the object and run again.

Needs a SeC checkpoint in `ComfyUI/models/sams` — see `bat_sec/NOTICE.md`.
Wire a **🦇 SeC Advanced Params** node into `advanced` for model choice,
device, tracking direction and the rest.
"""

    def _preview_payload(self, frames):
        """Strided, downscaled JPEG strip for the editor canvas.

        Coordinates stay in full-resolution frame space — the true w/h ride
        along so the JS scales between display and image space itself.
        """
        count = int(frames.shape[0])
        stride = max(1, -(-count // PREVIEW_MAX_FRAMES))  # ceil, so the strip never exceeds the cap

        strip = []
        for i in range(0, count, stride):
            # Same RGB coercion the segmentation itself uses: a grey or
            # grey+alpha batch used to segment fine and then crash HERE,
            # throwing away the finished run.
            img = Image.fromarray(rt.frame_to_rgb_uint8(frames[i]), "RGB")
            if max(img.size) > PREVIEW_MAX_DIM:
                r = PREVIEW_MAX_DIM / max(img.size)
                img = img.resize((max(1, int(img.width * r)), max(1, int(img.height * r))), Image.BILINEAR)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=PREVIEW_JPEG_QUALITY)
            strip.append(base64.b64encode(buf.getvalue()).decode("utf-8"))

        return {
            "frames": strip,
            "w": [int(frames.shape[2])],
            "h": [int(frames.shape[1])],
            "stride": [int(stride)],
            "frame_count": [count],
        }

    def _send_preview(self, unique_id, frames):
        """Push the strip to this node's editor now, outside a normal return.

        For a run that is about to stop with an error: ComfyUI only sends a
        node's ``ui`` when it returns, so a prompt-less run never gave the
        editor a picture to click on — the strip was the very thing the artist
        needed to make the prompt. This sends the same "executed" message the
        executor would, which the frontend routes to onExecuted like any run.
        Returns False when there is no browser to send to (API run, tests).
        """
        try:
            import server
        except ImportError:                       # outside ComfyUI (tests)
            return False
        # The node id comes from the executing context, not a hidden UNIQUE_ID
        # input: declaring UNIQUE_ID makes core put the node id in the cache
        # key (comfy_execution/caching.py), so a paste or a convert-to-subgraph
        # re-ran the 4B model on an unchanged clip.
        prompt_id = None
        if not unique_id:
            try:
                from comfy_execution.utils import get_executing_context
                ctx = get_executing_context()
                if ctx is not None:
                    unique_id, prompt_id = ctx.node_id, ctx.prompt_id
            except Exception:
                pass
        try:
            instance = server.PromptServer.instance
            if not unique_id or instance.client_id is None:
                return False
            instance.send_sync("executed", {
                "node": unique_id,
                "display_node": unique_id,
                "output": stash_ui(self._preview_payload(frames)),
                # The frontend drops an "executed" for another workflow's prompt.
                "prompt_id": prompt_id or getattr(instance, "last_prompt_id", None),
            }, instance.client_id)
            return True
        except Exception as exc:
            logger.warning("[Bat SeC] could not send the clip to the editor: %s", exc)
            return False

    def segment(self, frames, points_store, coordinates, neg_coordinates, bbox_store,
                bboxes, width, height, frame_index_select, auto_unload_model,
                mask_preview=rt.MASK_PREVIEW_DEFAULT, advanced=None, input_mask=None,
                unique_id=None, prompt=None):
        # Prompts first, model second: checking them costs nothing, the 4B
        # build ~40 s. With nothing to seed from, hand the editor the clip so
        # the artist can place the point, then stop with the same message.
        try:
            prompts = rt.prepare_prompts(
                frames,
                positive_points=coordinates,
                negative_points=neg_coordinates,
                bbox=bboxes,
                input_mask=input_mask,
                # The editor's coord space is its width/height widgets, which
                # track its background plate. If someone loaded a proxy as the
                # plate, the clicks are in proxy space — rescale them onto the
                # real frames instead of segmenting the wrong pixels.
                editor_size=(int(width), int(height)),
                # The widget reads 'frame_index_select' for artists; the runtime
                # keeps SeC's own term for the same thing.
                annotation_frame_idx=frame_index_select,
            )
        except rt.NoPromptError as exc:
            if self._send_preview(unique_id, frames):
                raise rt.NoPromptError(
                    f"{exc} The clip is now in the editor: place the point and run again.") from None
            raise

        settings = adv.resolve(advanced)

        model_file = settings["model_file"]
        if not model_file:
            # No advanced node wired (or it reported "no model"): take whatever
            # list_sec_models ranks first, which is the fp16 single file when
            # present. Nothing installed -> "" and get_model auto-downloads it.
            available = rt.list_sec_models()
            model_file = available[0]["name"] if available else ""

        model, cache_key = rt.get_model(
            model_file,
            device=settings["device"],
            use_flash_attn=settings["use_flash_attn"],
            allow_mask_overlap=settings["allow_mask_overlap"],
            auto_download=settings["auto_download"],
            memory_required=rt.inference_memory_estimate(
                frames.shape[0], settings["offload_video_to_cpu"]),
        )

        try:
            masks = rt.segment(
                model,
                frames,
                prompts=prompts,
                tracking_direction=settings["tracking_direction"],
                annotation_frame_idx=frame_index_select,
                object_id=settings["object_id"],
                max_frames_to_track=settings["max_frames_to_track"],
                mllm_memory_size=settings["mllm_memory_size"],
                offload_video_to_cpu=settings["offload_video_to_cpu"],
            )
        finally:
            # Ours must be the last reference to go: release() can only give
            # the memory back once nothing else holds the model.
            model = None
            if auto_unload_model:
                rt.release(cache_key)

        return {
            # The strip is up to 240 JPEGs (15-20 MB); kept out of the prompt
            # history via a sidecar file that web/bat_ui_ref.js resolves.
            "ui": stash_ui(self._preview_payload(frames)),
            "result": (masks, rt.preview_output(frames, masks, mask_preview, prompt)),
        }
