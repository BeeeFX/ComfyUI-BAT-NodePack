/**
 * 🦇 Points Editor: the node's editor, on the shared point canvas.
 *
 * Behaviour spec: docs/points-editor-spec.md; the canvas is
 * web/bat_point_canvas.js. The five state widgets (points_store, coordinates,
 * neg_coordinates, bbox_store, bboxes) are hidden: the canvas reads and writes
 * them in the formats saved workflows hold, so old workflows load unchanged.
 *
 * The picture: the run's bg_image (sent back as a preview with the plate's
 * true size), or an image pasted, dropped or loaded onto the node. It is kept
 * in the pack's preview cache so a reopened workflow shows it, and it is NOT
 * saved into the workflow (old saves' `properties.imgData` is still read).
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { PointCanvas } from "./bat_point_canvas.js";
import { addBatDOMWidget, clampNodeSize, setBatWidgetHidden } from "./bat_node_layout.js";
import { addBatFullscreen } from "./bat_fullscreen.js";
import { batTrack, batReplayLastExecution, batNodeCacheKey, batCacheSet } from "./bat_lifecycle.js";

const NODE_TYPE = "Bat_PointsEditor";
const STATE_WIDGETS = ["points_store", "coordinates", "neg_coordinates", "bbox_store", "bboxes"];

function cacheKey(node) { return batNodeCacheKey(app, "bat_pe", node); }

function readCache(node) {
    try { return JSON.parse(localStorage.getItem(cacheKey(node)) || "null"); } catch (_) { return null; }
}

function writeCache(node, src, w, h) {
    // A convenience only: when the budget or the quota says no, the picture
    // simply comes back with the next run.
    batCacheSet(cacheKey(node), JSON.stringify({ src, w, h }));
}

/** The picture an old save kept in properties.imgData: {base64, type} (a
 *  pasted or loaded image) or {filename} (a file in ComfyUI's temp folder),
 *  with the plate's size in origWidth / origHeight. Read, never written. */
export function legacyPicture(imgData, apiURL) {
    if (!imgData || typeof imgData !== "object") return null;
    let src = null;
    if (imgData.base64) src = `data:${imgData.type || "image/png"};base64,${imgData.base64}`;
    else if (imgData.filename) {
        src = apiURL(`/view?filename=${encodeURIComponent(imgData.filename)}&type=temp`);
    }
    return src ? { src, w: Number(imgData.origWidth) || 0, h: Number(imgData.origHeight) || 0 } : null;
}

function fileToDataURL(file) {
    return new Promise((resolve, reject) => {
        const fr = new FileReader();
        fr.onload = () => resolve(fr.result);
        fr.onerror = () => reject(fr.error);
        fr.readAsDataURL(file);
    });
}

function setupEditor(node) {
    const track = batTrack(node);
    const widgets = {};
    for (const name of [...STATE_WIDGETS, "width", "height"]) {
        widgets[name] = node.widgets?.find((w) => w.name === name);
    }
    for (const name of STATE_WIDGETS) if (widgets[name]) setBatWidgetHidden(node, widgets[name], true);

    const usePicture = async (file) => {
        try {
            const src = await fileToDataURL(file);
            editor.setPicture(src);
            const img = new Image();
            img.onload = () => writeCache(node, src, img.naturalWidth, img.naturalHeight);
            img.src = src;
        } catch (e) {
            console.warn("[🦇 Points Editor] could not read the image:", e);
        }
    };

    const editor = new PointCanvas({
        track,
        widgets,
        onChange: () => node.setDirtyCanvas?.(true, true),
        onFile: usePicture,
        onLoadImage: () => {
            const input = document.createElement("input");
            input.type = "file"; input.accept = "image/*";
            input.addEventListener("change", () => { if (input.files?.[0]) usePicture(input.files[0]); });
            input.click();
        },
        // A fresh node's point is seeded in the middle of the default 512
        // space; when the first picture sets the real size, an untouched seed
        // moves to the middle of the picture instead of staying off-centre.
        onPlateResized: () => {
            const seed = node._batPESeed, s = editor.state;
            if (!seed || s.neg.length || s.box || s.pos.length !== 1
                || s.pos[0].x !== seed.x || s.pos[0].y !== seed.y) return;
            s.pos[0] = { x: editor.W / 2, y: editor.H / 2 };
            node._batPESeed = { ...s.pos[0] };
            editor.save();
        },
        onClearImage: () => {
            editor.clearPicture();
            try { localStorage.removeItem(cacheKey(node)); } catch (_) {}
            if (node.properties) delete node.properties.imgData;
        },
    });

    for (const name of ["width", "height"]) {
        const w = widgets[name];
        if (!w) continue;
        const orig = w.callback;
        w.callback = function (...args) {
            const r = orig?.apply(this, args);
            editor.render();
            return r;
        };
    }

    node._batPE = editor;
    node.pasteFile = (file) => {
        if (!file?.type?.startsWith("image/")) return false;
        usePicture(file);
        return true;
    };

    const widget = addBatDOMWidget(node, "points_editor", "points_editor", editor.root, {
        minWidth: 420, height: 420, growable: true,
    });
    addBatFullscreen(node, widget, editor.root);
    clampNodeSize(node, 420, 420);

    // After a load has had its chance to configure the node (it runs right
    // after onNodeCreated): bring the picture back, and seed a fresh node.
    track.timeout(setTimeout(() => {
        // Saves made before the rewrite kept the picture in the workflow.
        const old = legacyPicture(node.properties?.imgData, (p) => api.apiURL(p));
        const cached = readCache(node);
        if (old) {
            editor.setPicture(old.src, old.w, old.h, { resize: false });
            // Moved into the local preview cache and out of the node, so the
            // next save no longer carries the picture inside the workflow.
            if (old.src.startsWith("data:")) writeCache(node, old.src, old.w, old.h);
            delete node.properties.imgData;
        } else if (cached?.src) {
            editor.setPicture(cached.src, cached.w, cached.h, { resize: false });
        }
        const s = editor.state;
        if (!node._batPEConfigured && !s.pos.length && !s.neg.length && !s.box) {
            // A fresh node starts with one positive point in the middle.
            s.pos.push({ x: editor.W / 2, y: editor.H / 2 });
            node._batPESeed = { ...s.pos[0] };
            editor.save();
            editor.render();
        }
    }, 0));
}

app.registerExtension({
    name: "BAT.PointsEditor",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        // A graph reload (Ctrl+Z is one) rebuilds every node: replay the last
        // run's picture into the new instance.
        batReplayLastExecution(nodeType);

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            setupEditor(this);
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            this._batPEConfigured = true;
            this._batPE?.load();
            return r;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted ? onExecuted.apply(this, arguments) : undefined;
            const one = (v) => (Array.isArray(v) ? v[0] : v);
            const b64 = one(message?.bg_image);
            if (b64 && this._batPE) {
                const src = `data:image/jpeg;base64,${b64}`;
                const w = Number(one(message.bg_w)) || 0, h = Number(one(message.bg_h)) || 0;
                this._batPE.setPicture(src, w, h);
                writeCache(this, src, w, h);
            }
            return r;
        };
    },
});
