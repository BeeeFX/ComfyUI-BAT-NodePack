/**
 * Small helpers the 🦇 SeC and 🦇 SAM 3.1 Segmenters share:
 *
 *   chainCallback        run a node callback after the one already there
 *   resolveSourcePreview the picture the node feeding an input is showing
 *   captureVideoFrame    a video element's current frame, as a canvas
 *
 * Written for this pack. They replace helpers that came with the editor
 * forked from KJNodes (web/bat_points_editor/, removed); no code from it.
 */

import { api } from "../../scripts/api.js";
import { inputLink } from "./bat_links.js";

/** Make `object[property]` call what was there first, then `callback`, with
 *  the same `this` and arguments. The first call's return value is kept. */
export function chainCallback(object, property, callback) {
    if (!object) return;
    const before = object[property];
    object[property] = function (...args) {
        const r = typeof before === "function" ? before.apply(this, args) : undefined;
        callback.apply(this, args);
        return r;
    };
}

/** Upstream hops followed through reroutes and pass-through nodes. */
const MAX_HOPS = 6;

/** The <video> element a node shows in one of its DOM widgets, if any. */
function nodeVideo(node) {
    for (const w of node.widgets || []) {
        const el = w?.element;
        if (!el) continue;
        const v = el.tagName === "VIDEO" ? el : el.querySelector?.("video");
        if (v) return v;
    }
    return null;
}

/** /view URL for an image widget value such as "clip/frame.png [input]". */
function viewURL(value) {
    let name = String(value || "").trim();
    if (!name) return null;
    let type = "input";
    const m = name.match(/^(.*?)\s*\[(input|output|temp)\]$/);
    if (m) { name = m[1]; type = m[2]; }
    const cut = name.lastIndexOf("/");
    const subfolder = cut >= 0 ? name.slice(0, cut) : "";
    const filename = cut >= 0 ? name.slice(cut + 1) : name;
    return api.apiURL(`/view?filename=${encodeURIComponent(filename)}&type=${type}`
        + `&subfolder=${encodeURIComponent(subfolder)}`);
}

/**
 * What the node feeding `node`'s input `slot` is showing, followed upstream
 * through reroutes: `{ isVideo: true, videoEl }` for a node playing a video,
 * else `{ url }` for its preview image or its image widget's file. null when
 * nothing upstream shows a picture.
 */
export function resolveSourcePreview(node, slot, hops = 0) {
    const link = inputLink(node, slot);
    if (!link || hops > MAX_HOPS) return null;
    const origin = node.graph?.getNodeById?.(link.origin_id);
    if (!origin) return null;

    const video = nodeVideo(origin);
    if (video) return { isVideo: true, videoEl: video, node: origin };
    const shown = origin.imgs?.[0]?.src;
    if (shown) return { url: shown, node: origin };
    const imageWidget = origin.widgets?.find((w) => w.name === "image" && typeof w.value === "string");
    const url = imageWidget ? viewURL(imageWidget.value) : null;
    if (url) return { url, node: origin };

    // A reroute or a pass-through: look further up its first image input.
    const next = (origin.inputs || []).findIndex((i) => !i.type || i.type === "IMAGE" || i.type === "*");
    return next >= 0 ? resolveSourcePreview(origin, next, hops + 1) : null;
}

/** Call `callback(canvas)` with `video`'s current frame, once it has one. */
export function captureVideoFrame(video, callback) {
    const grab = () => {
        const c = document.createElement("canvas");
        c.width = video.videoWidth || 1;
        c.height = video.videoHeight || 1;
        c.getContext("2d").drawImage(video, 0, 0, c.width, c.height);
        callback(c);
    };
    // HAVE_CURRENT_DATA (2): a frame is there to draw.
    if (video.readyState >= 2) grab();
    else video.addEventListener("loadeddata", grab, { once: true });
}
