/**
 * Bat SeC Segmenter — front-end.
 *
 * Puts the BAT Points Editor canvas on the Bat_SecSegmenter node and keeps its
 * background plate in sync with `frame_index_select`.
 *
 * The canvas is the one 🦇 Points Editor uses (web/bat_point_canvas.js); only
 * the background sourcing differs. Reaching the
 * annotation frame without running a multi-minute segmentation takes three
 * strategies, tried best-first:
 *
 *   1. Post-run strip — after any execution the node ships back a strided JPEG
 *      strip of the whole clip (`ui.frames`). A run with no prompt yet sends
 *      it too, just before it stops with "No usable prompt" (Python pushes the
 *      "executed" message itself), so a clip none of the strategies below can
 *      reach still gets a picture to click on. Scrubbing frame_index_select
 *      then re-previews instantly from memory, no re-run. This is the only
 *      source that is guaranteed to be the exact pixels SeC will see — for the
 *      frames it holds (every `stride`-th) and only while the upstream it was
 *      cut from is unchanged (see liveStrip). Between strip frames the file
 *      source goes first; the nearest strip frame is only a fallback.
 *   2. Upstream file — if the chain feeding `frames` resolves to a node holding
 *      a file path, decode frame N server-side via the existing
 *      /bat/frame-picker/frame route (video, stills, EXR, image sequences).
 *      Live, exact, no execution. Approximate only if something between that
 *      node and this one retimes or trims.
 *   3. Upstream node preview — the stock resolveSourcePreview path (LoadImage's
 *      image widget, VHS's videopreview element). Gives frame 0 / the current
 *      video position rather than frame N.
 *
 * Plus the editor's own paste / drag / "Load Image" for setting a plate by hand,
 * which always wins until the next successful auto-update.
 *
 * A plate sourced this way lives only in the editor (and a per-node
 * localStorage copy of the annotation frame): it is never saved into the
 * workflow. clone() hands the copy the strip + cached plate so duplicating a
 * node doesn't blank its canvas.
 *
 * The same upstream resolution also bounds `frame_index_select` — see
 * updateFrameBounds. It indexes the frame batch, and the runtime RAISES on an
 * out-of-range value, so the widget's max is narrowed to the batch length as
 * soon as that can be worked out.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { chainCallback, resolveSourcePreview, captureVideoFrame } from "./bat_points_editor/utility.js";
import { PointCanvas, legacyPicture } from "./bat_point_canvas.js";
import { addBatDOMWidget, clampNodeSize, setBatWidgetHidden } from "./bat_node_layout.js";
import { addBatFullscreen } from "./bat_fullscreen.js";
import { batNodeCacheKey, batCacheSet, batReplayLastExecution, batPreviewWillReplay, batTrack } from "./bat_lifecycle.js";
import { namedInputLink } from "./bat_links.js";
import {
    findPathSource, widgetNum, sourceFrameIndex, sourceBatchLength, fileFrameCount, loadImage,
} from "./bat_clip_source.js";

const NODE_TYPE = "Bat_SecSegmenter";

// Widgets that exist only to carry editor state to Python. All hidden — the
// canvas is the interface. Names must match bat_sec_segmenter.py's INPUT_TYPES.
const PLUMBING_WIDGETS = [
    "points_store", "coordinates", "neg_coordinates",
    "bbox_store", "bboxes", "width", "height",
];

/**
 * Identity of a path source's output: the file plus every widget that trims or
 * steps it. Two equal signatures mean the same batch arrives.
 */
function pathSourceSig(sourceNode, path) {
    return [
        path,
        sourceNode.type,
        widgetNum(sourceNode, "start_frame", ""),
        widgetNum(sourceNode, "end_frame", ""),
        widgetNum(sourceNode, "skip_first_frames", ""),
        widgetNum(sourceNode, "frame_load_cap", ""),
        widgetNum(sourceNode, "select_every_nth", ""),
    ].join("|");
}

/**
 * Which strip slot shows batch frame `batchIdx`, or -1.
 *
 * The strip holds every `stride`-th frame, so only multiples of the stride are
 * exact. `exactOnly` refuses the rest — the caller then asks the upstream file
 * for the real frame and only falls back to the nearest slot if that fails.
 * Picking points on a neighbouring frame of a fast-moving object misses it.
 */
function stripSlot(strip, batchIdx, exactOnly) {
    const count = strip?.frames?.length || 0;
    if (!count) return -1;
    const stride = Math.max(1, strip.stride || 1);
    if (exactOnly && batchIdx % stride !== 0) return -1;
    // Clamp so an out-of-range index still shows something.
    return Math.min(count - 1, Math.max(0, Math.round(batchIdx / stride)));
}

// ── per-node preview state ──────────────────────────────────────────────────

function stripCacheKey(node) {
    // Workflow-scoped: keying on node.id alone collides across graphs, which
    // would restore another shot's plate at another shot's dimensions.
    return batNodeCacheKey(app, "bat_sec_plate", node);
}

function saveCachedPlate(node, data) {
    try { batCacheSet(stripCacheKey(node), JSON.stringify(data)); }
    catch (_) { /* quota or storage disabled — the plate is a convenience, not state */ }
}

function loadCachedPlate(node) {
    try {
        const raw = localStorage.getItem(stripCacheKey(node));
        return raw ? JSON.parse(raw) : null;
    } catch (_) { return null; }
}

/**
 * What feeds `frames` right now: the link's origin plus, when the chain reaches
 * a file-backed loader, that loader's path and trim. Stamped onto the strip at
 * ingest so a strip from another clip (reconnected, retrimmed, or a duplicated
 * node wired elsewhere) is recognised as stale instead of being shown — and
 * used to bound frame_index_select — as if it were this clip.
 */
function upstreamSignature(node) {
    const link = namedInputLink(node, "frames");
    const source = findPathSource(node);
    return [
        link ? `${link.origin_id}:${link.origin_slot}` : "-",
        source ? pathSourceSig(source.node, source.path) : "",
    ].join("#");
}

/** The post-run strip, or null once the upstream it was cut from has changed. */
function liveStrip(node) {
    const strip = node._batSecStrip;
    if (!strip) return null;
    if (strip.sig !== upstreamSignature(node)) {
        node._batSecStrip = null;
        return null;
    }
    return strip;
}

// ── the editor ──────────────────────────────────────────────────────────────

function fileToDataURL(file) {
    return new Promise((resolve, reject) => {
        const fr = new FileReader();
        fr.onload = () => resolve(fr.result);
        fr.onerror = () => reject(fr.error);
        fr.readAsDataURL(file);
    });
}

/**
 * The point canvas (web/bat_point_canvas.js, shared with 🦇 Points Editor) on
 * this node. `node.editor` is the canvas; the plate setter and the
 * strategies above paint onto it. Unlike the Points Editor there is no seed
 * point: SAM2 drops a frame's mask prompt the moment any point lands on it,
 * so a default point would silently replace a wired input_mask.
 */
function setupSecEditor(node) {
    const track = batTrack(node);
    const widgets = {};
    for (const name of PLUMBING_WIDGETS) {
        widgets[name] = node.widgets?.find((w) => w.name === name);
        if (widgets[name]) setBatWidgetHidden(node, widgets[name], true);
    }
    const usePicture = async (file) => {
        try { editor.setPicture(await fileToDataURL(file)); }
        catch (e) { console.warn("[Bat SeC] could not read the image:", e); }
    };
    const editor = new PointCanvas({
        track,
        widgets,
        emptyHint: ["No picture yet",
                    "Run once (or connect a clip) to load it, then Shift+click the object"],
        onChange: () => node.setDirtyCanvas?.(true, true),
        onFile: usePicture,
        menu: [
            ["Refresh from clip", () => refreshPlate(node, { allowNodePreview: true })],
            ["Load Image…", () => {
                const input = document.createElement("input");
                input.type = "file"; input.accept = "image/*";
                input.addEventListener("change", () => { if (input.files?.[0]) usePicture(input.files[0]); });
                input.click();
            }],
            ["Clear Image", () => {
                editor.clearPicture();
                if (node.properties) delete node.properties.imgData;
            }],
        ],
    });
    node.editor = editor;
    node.pasteFile = (file) => {
        if (!file?.type?.startsWith("image/")) return false;
        usePicture(file);
        return true;
    };
    // Room for the three visible widgets above it (frame_index_select,
    // auto_unload_model, mask_preview).
    const widget = addBatDOMWidget(node, "sec_editor", "sec_editor", editor.root, {
        minWidth: 460, height: 460, growable: true,
    });
    addBatFullscreen(node, widget, editor.root);
    clampNodeSize(node, 460, 460);
}

// ── background updating ─────────────────────────────────────────────────────

/**
 * Install `node.batSecSetPlate(img, realW, realH)`.
 *
 * Shows the plate with the clip's TRUE resolution as the editor's coordinate
 * space, even when the preview pixels are a downscaled proxy. Clicks then
 * land in real frame space and Python's scale_prompts becomes a no-op.
 * Without the true size the coordinate space would silently become the
 * proxy's size.
 */
function installPlateSetter(node) {
    node.batSecSetPlate = (img, realW, realH) => {
        node.editor?.showPicture(img, realW || 0, realH || 0);
    };
}

/** Strategy 1 — the strip returned by the last execution. `exactOnly` limits
 *  it to frames the strip really holds (see stripSlot). */
async function plateFromStrip(node, batchIdx, { exactOnly = false } = {}) {
    const strip = liveStrip(node);
    const slot = stripSlot(strip, batchIdx, exactOnly);
    const img = slot >= 0 ? strip.frames[slot] : null;
    if (!img) return false;

    node.batSecSetPlate(img, strip.w, strip.h);
    return true;
}

/** Strategy 2 — decode frame N out of an upstream file, server-side.
 *
 * Uses the frame-picker route rather than the video-loader one: it is the same
 * shape but also handles stills, EXR and image sequences.
 */
async function plateFromUpstreamFile(node, batchIdx, stale = () => false) {
    const source = findPathSource(node);
    if (!source) return false;

    // Pass the clip length so the mapping clamps exactly the way the loader
    // does; 0 when we can't find out, which just means no clamp.
    const fileFrame = sourceFrameIndex(
        source.node, batchIdx, await fileFrameCount(source.path));
    const encPath = encodeURIComponent(source.path);

    // Ask for the file's true dimensions so the editor's coord space is native
    // even though the JPEG we fetch is capped at 1024 on the long edge. Only
    // video files answer this; for anything else we fall back to the JPEG's own
    // size and let Python's scale_prompts map the clicks back up.
    let realW = 0, realH = 0;
    try {
        const res = await fetch(api.apiURL(`/bat/video-info?path=${encPath}`));
        if (res.ok) {
            const info = await res.json();
            if (info?.ok) { realW = Number(info.width) || 0; realH = Number(info.height) || 0; }
        }
    } catch (_) { /* optimisation only */ }

    try {
        const img = await loadImage(
            api.apiURL(`/bat/frame-picker/frame?path=${encPath}&frame=${fileFrame}&max_w=1024`)
        );
        // Checked HERE, not by the caller after we return: by then a slow
        // decode would already have painted over a newer scrub position.
        // Report success so the caller doesn't fall through and paint too.
        if (stale()) return true;
        node.batSecSetPlate(img, realW, realH);
        return true;
    } catch (_) {
        return false;
    }
}

/** Strategy 3 — whatever preview the immediate upstream node already has. */
async function plateFromNodePreview(node, stale = () => false) {
    const slots = (node.inputs ?? [])
        .map((inp, i) => (inp.name === "frames" ? i : -1))
        .filter((i) => i >= 0);

    for (const slot of slots) {
        const source = resolveSourcePreview(node, slot);
        if (!source) continue;

        if (source.isVideo && source.videoEl) {
            await new Promise((resolve) => {
                captureVideoFrame(source.videoEl, (canvas) => {
                    // May fire long after the 2s timeout below gave up on it.
                    if (!stale()) node.batSecSetPlate(canvas, canvas.width, canvas.height);
                    resolve();
                });
                // captureVideoFrame waits on loadeddata and may never fire.
                setTimeout(resolve, 2000);
            });
            return true;
        }
        if (source.url) {
            try {
                const img = await loadImage(source.url, { crossOrigin: true });
                if (!stale()) node.batSecSetPlate(img, img.width, img.height);
                return true;
            } catch (_) { /* try the next slot */ }
        }
    }
    return false;
}

/**
 * Refresh the plate for the current frame_index_select.
 *
 * Serialised per node via a generation counter: frame_index_select fires a
 * callback per arrow-key press, and without this the slowest fetch would win
 * and leave the canvas showing a frame the user has already scrubbed past.
 */
async function refreshPlate(node, { allowNodePreview = true } = {}) {
    if (!node.editor) return;

    // Re-derive the widget bounds here as well as on connect/run, so retrimming
    // the upstream loader takes effect without a re-run. Cheap: it short-
    // circuits on an unchanged trim signature, and the file's frame count is
    // cached per path. Deliberately not awaited — scrubbing must stay
    // responsive. It cannot recurse: the clamp fires this function again, but
    // by then the signature matches and updateFrameBounds returns immediately.
    updateFrameBounds(node);

    const gen = (node._batSecPlateGen = (node._batSecPlateGen || 0) + 1);
    const idxWidget = node.widgets?.find((w) => w.name === "frame_index_select");
    const batchIdx = Math.max(0, Number(idxWidget?.value) || 0);

    const stale = () => gen !== node._batSecPlateGen || !node.editor;

    // An exact strip frame first; then the real frame from the file; only then
    // the nearest strip frame, which beats strategy 3's frame-0-ish preview.
    if (await plateFromStrip(node, batchIdx, { exactOnly: true })) return;
    if (stale()) return;
    if (await plateFromUpstreamFile(node, batchIdx, stale)) return;
    if (stale()) return;
    if (await plateFromStrip(node, batchIdx)) return;
    if (allowNodePreview && await plateFromNodePreview(node, stale)) return;
}

/** Paint a cached plate onto the editor. Returns false if there was nothing
 *  usable, so callers can fall through to a live refresh. */
async function applyCachedPlate(node, cached) {
    if (!cached?.frame) return false;
    try {
        const img = await loadImage(`data:image/jpeg;base64,${cached.frame}`);
        if (!node.editor) return false;
        node.batSecSetPlate(img, cached.w, cached.h);
        return true;
    } catch (_) {
        return false;
    }
}

// ── frame_index_select bounds ───────────────────────────────────────────────

/**
 * Constrain `frame_index_select` to the batch that will actually arrive.
 *
 * The widget ships with max=999999 because Python can't know the batch length
 * until execution — but `bat_sec_runtime.segment` RAISES on an out-of-range
 * annotation index, so typing a plausible-looking frame number and hitting Run
 * costs you a failed job several seconds in. Once we can work out the length
 * we clamp the widget so the mistake isn't reachable.
 *
 * Two sources, best first:
 *   1. The post-run strip's `frame_count` — exact, it IS what the node got.
 *   2. The upstream file's frame count via /bat/frame-picker/info, mapped
 *      through the loader's trim by sourceBatchLength().
 *
 * When neither answers (an unknown loader, a VRI, a generated batch) the
 * bounds are left wide open — a max that's too small would block a perfectly
 * valid index, which is worse than no max at all.
 */
// frame_index_select's max as declared in bat_sec_segmenter.py.
const FRAME_INDEX_MAX = 999999;

/** Undo a narrowing once the batch length can no longer be worked out. */
function widenFrameBounds(node, widget) {
    node._batSecBoundsSig = null;
    if (!node._batSecBoundsNarrowed) return;
    node._batSecBoundsNarrowed = false;
    widget.options = widget.options || {};
    widget.options.max = FRAME_INDEX_MAX;
    node.graph?.setDirtyCanvas(true, true);
}

async function updateFrameBounds(node) {
    const widget = node.widgets?.find((w) => w.name === "frame_index_select");
    if (!widget) return;

    // liveStrip, not the raw field: a strip from a clip that is no longer
    // wired in would otherwise clamp the index to the OLD clip's length.
    let count = Number(liveStrip(node)?.frameCount) || 0;

    if (!count) {
        const source = findPathSource(node);
        // Unknown length — better no max than a wrong one. Actively reopen a
        // max narrowed for a clip that is no longer wired in, or it would keep
        // blocking valid indices into the new one.
        if (!source) { widenFrameBounds(node, widget); return; }
        // Cache per (path + trim settings): this runs on every connection
        // change and every execution, and the answer only moves when one of
        // those inputs does.
        const sig = pathSourceSig(source.node, source.path);
        if (node._batSecBoundsSig === sig) return;

        const fileFrames = await fileFrameCount(source.path);
        if (!fileFrames) { widenFrameBounds(node, widget); return; }

        node._batSecBoundsSig = sig;
        count = sourceBatchLength(source.node, fileFrames);
    }

    if (!count || count < 1) return;

    const max = count - 1;
    widget.options = widget.options || {};
    widget.options.min = 0;
    widget.options.max = max;
    node._batSecBoundsNarrowed = true;
    // Snap a now-illegal value into range rather than leaving it to fail at
    // execute time. Only ever narrows, so it can't silently move a valid pick.
    const current = Number(widget.value) || 0;
    if (current > max || current < 0) {
        widget.value = Math.min(Math.max(0, current), max);
        console.info(`[Bat SeC] frame_index_select ${current} is outside the ` +
                     `${count}-frame batch (0-${max}); clamped to ${widget.value}.`);
        widget.callback?.(widget.value);
    }
    node.graph?.setDirtyCanvas(true, true);
}

// ── extension ───────────────────────────────────────────────────────────────

app.registerExtension({
    name: "BATNodePack.SecSegmenter",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_TYPE) return;

        // A graph reload (Ctrl+Z is one) destroys and rebuilds every node, so
        // replay the last run's preview payload into the new instance.
        batReplayLastExecution(nodeType);

        // Duplicating a node used to blank its canvas. The plate lives in two
        // places that a copy can't reach on its own — the in-memory strip from
        // the last run, and a localStorage entry keyed on the node's id (which
        // the copy doesn't have yet: LiteGraph assigns it in graph.add, after
        // clone() returns). So stash both on the copy here and let onAdded
        // apply them once it has an id.
        //
        // chainCallback can't be used: clone() has a return value.
        const origClone = nodeType.prototype.clone;
        nodeType.prototype.clone = function () {
            const copy = origClone ? origClone.apply(this, arguments) : null;
            if (copy) {
                if (this._batSecStrip) copy._batSecStrip = this._batSecStrip;
                const plate = loadCachedPlate(this);
                if (plate) copy._batSecPendingPlate = plate;
            }
            return copy;
        };

        chainCallback(nodeType.prototype, "onAdded", function () {
            const plate = this._batSecPendingPlate;
            if (!plate) return;
            delete this._batSecPendingPlate;
            // Re-key the cache onto this copy's own id so it survives a
            // reload the same way the original's does. This is the part that
            // actually matters: the editor usually doesn't exist yet at
            // onAdded (setupNode creates it on a 0ms timeout), so the paint
            // below is just a fast path and the copy's own startup pass picks
            // the plate up from the cache we've just written.
            saveCachedPlate(this, plate);
            applyCachedPlate(this, plate);
        });

        chainCallback(nodeType.prototype, "onNodeCreated", function () {
            const node = this;

            setupSecEditor(node);

            installPlateSetter(node);

            // Scrubbing the annotation frame re-previews it.
            const idxWidget = node.widgets?.find((w) => w.name === "frame_index_select");
            if (idxWidget) {
                const orig = idxWidget.callback;
                idxWidget.callback = function (...args) {
                    const r = orig?.apply(this, args);
                    refreshPlate(node);
                    return r;
                };
            }

            // Connecting or swapping the clip re-previews too. Debounced: a
            // reroute drag fires onConnectionsChange several times.
            chainCallback(node, "onConnectionsChange", function (type) {
                if (type != null && type !== 1) return;
                clearTimeout(node._batSecConnDebounce);
                node._batSecConnDebounce = setTimeout(() => {
                    // Bounds first: a shorter clip may make the current
                    // frame_index_select illegal, and refreshPlate should
                    // preview the clamped frame, not the stale one.
                    updateFrameBounds(node).finally(() => refreshPlate(node));
                }, 150);
            });

            // Show the last plate this machine saw for this node, so reopening
            // a workflow isn't a grey canvas until the first Run.
            setTimeout(async () => {
                if (!node.editor) return;
                // A save made before the rewrite may carry a pasted plate in
                // properties.imgData: show it, and drop it from the node so
                // the next save no longer carries the picture.
                const old = legacyPicture(node.properties?.imgData, (p) => api.apiURL(p));
                if (old) {
                    node.editor.setPicture(old.src, old.w, old.h, { resize: false });
                    delete node.properties.imgData;
                    updateFrameBounds(node);
                    return;
                }
                // A strip replayed from this session's last run beats the
                // cached plate — this fires after it, so bail rather than
                // overwrite the live plate with the stale one.
                if (batPreviewWillReplay(node)) { updateFrameBounds(node); return; }
                const cached = loadCachedPlate(node);
                if (!(await applyCachedPlate(node, cached))) refreshPlate(node);
                updateFrameBounds(node);
            }, 120);
        });

        // A loaded workflow's points and box reach the canvas once the
        // widgets hold their saved values.
        chainCallback(nodeType.prototype, "onConfigure", function () {
            this.editor?.load();
        });

        // Ingest the post-run strip.
        chainCallback(nodeType.prototype, "onExecuted", function (message) {
            if (!message) return;
            const one = (v) => (Array.isArray(v) ? v[0] : v);
            const frames = message.frames || [];
            const w = Number(one(message.w)) || 0;
            const h = Number(one(message.h)) || 0;
            if (!frames.length || !w || !h) return;

            const node = this;
            Promise.all(frames.map((b64) => loadImage(`data:image/jpeg;base64,${b64}`)))
                .then((images) => {
                    node._batSecStrip = {
                        frames: images,
                        w, h,
                        stride: Math.max(1, Number(one(message.stride)) || 1),
                        frameCount: Number(one(message.frame_count)) || images.length,
                        sig: upstreamSignature(node),
                    };

                    // The strip's frame_count is the exact batch length, so
                    // this is the most reliable moment to bound the widget.
                    updateFrameBounds(node);

                    const idx = Math.max(0, Number(
                        node.widgets?.find((wg) => wg.name === "frame_index_select")?.value) || 0);
                    refreshPlate(node);

                    // Cache only the annotation frame, not the whole strip —
                    // 240 base64 JPEGs would blow the localStorage quota.
                    const slot = stripSlot(node._batSecStrip, idx, false);
                    saveCachedPlate(node, { frame: frames[slot], w, h });
                })
                .catch((e) => console.error("[Bat SeC] could not decode preview strip:", e));
        });
    },
});
