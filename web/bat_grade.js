/**
 * Bat_Grade — live canvas preview of the grade settings.
 *
 * Workflow:
 *   1. User runs the node once → backend pushes a small JPEG of the
 *      ungraded input (and optional mask) to the canvas.
 *   2. As the artist drags the blackpoint/whitepoint/lift/gain/multiply/
 *      offset/gamma sliders, the JS applies the same Nuke-style formula
 *      to that thumbnail pixel-by-pixel and redraws.
 *   3. The actual graded full-resolution output is computed by the
 *      Python on the NEXT run — the preview is a fast approximation,
 *      not the bit-exact result.
 *
 * Why pixel-by-pixel JS instead of WebGL? A 384px thumbnail is ~150 k
 * pixels; the formula is ~10 multiply-adds per channel; modern V8
 * crunches that in well under 16 ms which is plenty for slider drags.
 * WebGL would be faster but pulls in a lot of boilerplate for no
 * perceptible win at this size.
 */

import { app } from "../../scripts/app.js";
import { addBatDOMWidget, clampNodeSize, setBatWidgetHidden } from "./bat_node_layout.js";
import {
    hdrSupported, decodeHdrTile, imageDataToSource, buildInspectBar,
} from "./bat_hdr_preview.js";
import { batNodeCacheKey, batCacheSet, batReplayLastExecution, batPreviewWillReplay } from "./bat_lifecycle.js";

const NODE_TYPE = "Bat_Grade";

/**
 * The grade's levels stage as one multiply-add, `in * a + b`. Must mirror
 * _apply_grade in bat_grade.py (tests/verify_crop_grade.py runs both). "nuke"
 * is Nuke's Grade (B = offset + lift - A*blackpoint); "legacy" is this node's
 * original formula, which also scaled lift by multiply. Bat_AnimatedGrade's
 * preview imports this too, so there is one copy of the maths in the browser.
 */
export function gradeCoefficients(bp, wp, lift, gain, mult, off, liftMode) {
    const wpMbp = Math.max(wp - bp, 1e-6);
    const a = (gain - lift) / wpMbp * mult;
    const b = liftMode === "legacy"
        ? (lift - bp * (gain - lift) / wpMbp) * mult + off
        : off + lift - a * bp;
    return { a, b };
}

export const CH_KEYS = ["lift", "gain", "gamma", "offset"];
export const CH_IDENTITY = { lift: 0, gain: 1, gamma: 1, offset: 0 };

/**
 * The channel_grade JSON -> { ch: {r,g,b: {lift,gain,gamma,offset}}, sat }.
 * Mirrors parse_channel_grade in bat_grade.py: per-channel values TRIM the
 * master (lift/offset add, gain/gamma multiply); missing or bad = identity.
 */
export function parseChannelGrade(raw) {
    const ch = {};
    for (const c of "rgb") ch[c] = { ...CH_IDENTITY };
    let sat = 1;
    let d = null;
    try { d = raw ? JSON.parse(raw) : null; } catch (_) { d = null; }
    if (d && typeof d === "object") {
        for (const c of "rgb") {
            for (const k of CH_KEYS) {
                const v = Number(d[c]?.[k]);
                if (d[c] && k in d[c] && Number.isFinite(v)) ch[c][k] = v;
            }
        }
        const s = Number(d.saturation);
        if ("saturation" in d && Number.isFinite(s)) sat = s;
    }
    return { ch, sat };
}

/**
 * Per-channel levels coefficients and 1/gamma, plus saturation, for the
 * master sliders trimmed by a parsed channel_grade. Mirrors _apply_grade_rgb.
 */
export function channelCoefficients(bp, wp, lift, gain, mult, off, gamma, liftMode, cg) {
    const A = [], B = [], invG = [];
    for (const c of "rgb") {
        const t = cg.ch[c];
        const { a, b } = gradeCoefficients(bp, wp, lift + t.lift, gain * t.gain, mult,
                                           off + t.offset, liftMode);
        A.push(a); B.push(b);
        invG.push(1 / Math.max(Math.max(gamma, 0.01) * t.gamma, 1e-6));
    }
    return { A, B, invG, sat: cg.sat };
}

/**
 * The channel switch: Master / R / G / B over one set of sliders, so the node
 * stays compact. Master is the node's own widgets; R/G/B edit that channel's
 * trims, stored as JSON in the hidden channel_grade widget. Saturation is one
 * value for the whole grade. Bat_AnimatedGrade's sidebar uses it too, with
 * read/write going to the keyframe under the playhead.
 */
export function buildChannelPanel({ read, write }) {
    const el = document.createElement("div");
    el.className = "bat-grade-channels";
    // Light text in both themes: the panel sits on the preview's dark background.
    el.style.cssText = "display:flex;flex-direction:column;gap:3px;padding:4px 6px;font:11px sans-serif;color:#ddd;";
    const row1 = document.createElement("div");
    row1.style.cssText = "display:flex;align-items:center;gap:4px;flex-wrap:wrap;";
    const row2 = document.createElement("div");
    row2.style.cssText = "display:grid;grid-template-columns:auto 1fr 3.6em;gap:2px 6px;align-items:center;";
    el.append(row1, row2);
    let active = "master";
    const chipStyle = (on, color) => `font:11px monospace;padding:1px 8px;border-radius:4px;cursor:pointer;border:1px solid ${on ? "#2e86c1" : "#555"};background:${on ? "#1f5f8b" : "#2a2a2a"};color:${color || "#ddd"};`;
    const chips = {};
    for (const [key, label, color] of [["master", "Master"], ["r", "R", "#ff8a8a"], ["g", "G", "#8aff9a"], ["b", "B", "#8ab8ff"]]) {
        const b = document.createElement("button");
        b.type = "button"; b.textContent = label;
        b.title = key === "master" ? "The node's sliders (all channels)" : `Trim the ${label} channel only`;
        b.addEventListener("click", (e) => { e.stopPropagation(); active = key; sync(); });
        chips[key] = [b, color];
        row1.appendChild(b);
    }
    const satLabel = document.createElement("span"); satLabel.textContent = "sat";
    const sat = document.createElement("input"); sat.type = "range"; sat.min = "0"; sat.max = "2"; sat.step = "0.01"; sat.style.cssText = "width:80px;flex:0 1 80px;min-width:30px;";
    sat.title = "Saturation of the graded result: 0 = grey, 1 = unchanged, 2 = doubled";
    const satVal = document.createElement("span"); satVal.style.cssText = "width:3.2em;text-align:right;font-family:monospace;";
    const reset = document.createElement("button"); reset.type = "button"; reset.textContent = "reset";
    reset.title = "Clear every channel trim and the saturation";
    reset.style.cssText = chipStyle(false);
    // Label, slider and value wrap as one group, so in a narrow panel (Animated
    // Grade's sidebar) "sat" stays beside its slider instead of on another line.
    const satGroup = document.createElement("span");
    satGroup.style.cssText = "display:inline-flex;align-items:center;gap:4px;margin-left:auto;white-space:nowrap;min-width:0;max-width:100%;";
    satGroup.append(satLabel, sat, satVal, reset);
    row1.append(satGroup);

    // gamma is a ratio, so its slider is log2: 0.25 .. 4 with 1.0 in the
    // middle, like the others' neutral (a linear 0.2 .. 3 put 1.0 at 29%).
    const RANGES = { lift: [-0.5, 0.5, 0.001], gain: [0, 2, 0.001], gamma: [-2, 2, 0.01], offset: [-0.5, 0.5, 0.001] };
    const toSlider = (k, v) => (k === "gamma" ? Math.log2(Math.max(v, 1e-6)) : v);
    const fromSlider = (k, s) => (k === "gamma" ? Math.round(2 ** s * 1000) / 1000 : s);
    const TIPS = {
        lift: "Adds to the master lift for this channel (raises its blacks)",
        gain: "Multiplies the master gain for this channel (scales its whites)",
        gamma: "Multiplies the master gamma for this channel; 1 = unchanged, centre of the slider",
        offset: "Adds to the master offset for this channel",
    };
    const sliders = {};
    for (const k of CH_KEYS) {
        const lab = document.createElement("span"); lab.textContent = k;
        const r = document.createElement("input"); r.type = "range";
        [r.min, r.max, r.step] = RANGES[k].map(String);
        // Shrink with the grid column: a range's ~130px intrinsic width pushed
        // the values out of Animated Grade's 200px sidebar.
        r.style.cssText = "width:100%;min-width:0;";
        r.title = lab.title = TIPS[k] + " (double-click to reset)";
        const v = document.createElement("span"); v.style.cssText = "text-align:right;font-family:monospace;";
        r.addEventListener("input", () => {
            const cg = read();
            cg.ch[active][k] = fromSlider(k, Number(r.value));
            write(cg); sync();
        });
        r.addEventListener("dblclick", () => {
            const cg = read(); cg.ch[active][k] = CH_IDENTITY[k]; write(cg); sync();
        });
        sliders[k] = { lab, r, v };
        row2.append(lab, r, v);
    }
    const masterNote = document.createElement("span");
    masterNote.textContent = "Master = the sliders above. Pick R, G or B to trim one channel (double-click a slider to reset it).";
    masterNote.style.cssText = "grid-column:1 / -1;color:#9aa;";
    row2.appendChild(masterNote);

    sat.addEventListener("input", () => { const cg = read(); cg.sat = Number(sat.value); write(cg); sync(); });
    reset.addEventListener("click", (e) => { e.stopPropagation(); write(parseChannelGrade("")); sync(); });
    for (const n of [sat]) n.addEventListener("pointerdown", (e) => e.stopPropagation());

    function sync() {
        const cg = read();
        for (const [key, [b, color]] of Object.entries(chips)) {
            const trimmed = key !== "master" && CH_KEYS.some((k) => cg.ch[key][k] !== CH_IDENTITY[k]);
            b.style.cssText = chipStyle(active === key, color);
            b.textContent = (key === "master" ? "Master" : key.toUpperCase()) + (trimmed ? "•" : "");
        }
        sat.value = String(cg.sat); satVal.textContent = cg.sat.toFixed(2);
        const ch = active === "master" ? null : cg.ch[active];
        for (const k of CH_KEYS) {
            const s = sliders[k];
            const show = !!ch;
            s.lab.style.display = s.r.style.display = s.v.style.display = show ? "" : "none";
            if (show) { s.r.value = String(toSlider(k, ch[k])); s.v.textContent = ch[k].toFixed(3); }
        }
        masterNote.style.display = ch ? "none" : "";
    }
    return { el, sync };
}

export function serialiseChannelGrade(cg) {
    // Only what differs from identity, so the saved JSON stays short and an
    // untouched node saves "" (and grades exactly as before).
    const out = {};
    for (const c of "rgb") {
        const d = {};
        for (const k of CH_KEYS) if (cg.ch[c][k] !== CH_IDENTITY[k]) d[k] = cg.ch[c][k];
        if (Object.keys(d).length) out[c] = d;
    }
    if (cg.sat !== 1) out.saturation = cg.sat;
    return Object.keys(out).length ? JSON.stringify(out) : "";
}

/**
 * Was this node saved before the `lift_mode` widget existed? Such a node was
 * graded with the original formula, so it has to load as "legacy" or its look
 * changes under the artist.
 *
 * Current frontends save `widgets_values_named` beside the positional array,
 * which answers the question directly. Without it (an older frontend), look at
 * the value sitting in lift_mode's POSITIONAL slot — restore is positional —
 * rather than at the array's length: BAT DOM widgets used to serialise a
 * trailing "" (docs/review-2026-09.md), so an old Grade's 11-entry array holds
 * that "" exactly where lift_mode now sits, and a missing or foreign value
 * there means the save predates the widget.
 */
export function savedBeforeLiftMode(node, info) {
    const named = info?.widgets_values_named;
    if (named && typeof named === "object") {
        return !Object.prototype.hasOwnProperty.call(named, "lift_mode");
    }
    const vals = info?.widgets_values;
    if (!Array.isArray(vals)) return false;
    // The same filter the serialiser applies, so the index lines up.
    const slot = (node.widgets || []).filter((w) => w.serialize !== false)
        .findIndex((w) => w.name === "lift_mode");
    if (slot < 0) return false;
    return vals[slot] !== "nuke" && vals[slot] !== "legacy";
}

/** onConfigure half of the above: pin a pre-lift_mode node to "legacy". */
export function restoreLegacyLiftMode(node, info) {
    const w = node.widgets?.find((x) => x.name === "lift_mode");
    if (!w || !savedBeforeLiftMode(node, info)) return false;
    w.value = "legacy";
    return true;
}

// localStorage preview cache. Mirrors the pattern in bat_roto.js /
// bat_animated_crop.js — gives the live canvas something to show on workflow
// reopen without bloating the workflow JSON. Workflow-scoped: a bare node.id
// is only unique within one graph, so another workflow's Grade with the same
// id showed this one's plate.
function _previewCacheKey(node) {
    return batNodeCacheKey(app, "bat_grade_preview", node);
}
function _saveCachedPreview(node, data) {
    try { batCacheSet(_previewCacheKey(node), JSON.stringify(data)); }
    catch (_) {}
}
function _loadCachedPreview(node) {
    try {
        const raw = localStorage.getItem(_previewCacheKey(node));
        return raw ? JSON.parse(raw) : null;
    } catch (_) { return null; }
}

function buildPreview(node) {
    const root = document.createElement("div");
    root.style.cssText = `
        position:relative; display:flex; flex-direction:column;
        background:#0a0a0a; border:1px solid #2a2a2a; border-radius:4px;
        overflow:hidden;
    `;

    const canvas = document.createElement("canvas");
    canvas.style.cssText = "width:100%; height:auto; display:block; background:#000;";
    root.appendChild(canvas);

    const hint = document.createElement("div");
    hint.style.cssText = `
        position:absolute; left:6px; bottom:4px; font:11px monospace;
        color:#9aa; pointer-events:none; text-shadow:0 1px 2px #000;
    `;
    hint.textContent = "Run once to populate the preview.";
    root.appendChild(hint);

    const ctx = canvas.getContext("2d", { willReadFrequently: true });

    // Cached sources so we don't re-decode on every slider drag. Both are the
    // SourceBuffer shape from bat_hdr_preview.js — RGB interleaved Float32,
    // stride 3 — so the pixel loop below never branches on which one is live.
    const state = {
        sourceBitmap: null,    // <img> of the ungraded input (kept for debugging)
        source8:      null,    // SourceBuffer decoded from the 8-bit JPEG
        sourceHdr:    null,    // SourceBuffer decoded from the 16-bit tile, or null
        maskImg:      null,    // <img> of the input mask, or null
        maskCache:    new Map(),   // "WxH" -> Float32Array, rasterised on demand
    };
    node._batGradeState = state;

    // The high-precision tile and the JPEG are different sizes (256px vs 384px
    // long edge), so the mask has to be rasterised per source size rather than
    // once at ingest. Cached because a slider drag repaints every frame.
    function maskFor(w, h) {
        if (!state.maskImg) return null;
        const key = `${w}x${h}`;
        const hit = state.maskCache.get(key);
        if (hit) return hit;
        const c = document.createElement("canvas");
        c.width = w; c.height = h;
        const mctx = c.getContext("2d", { willReadFrequently: true });
        // Stretch to match, same as the backend does before applying.
        mctx.drawImage(state.maskImg, 0, 0, w, h);
        const px = mctx.getImageData(0, 0, w, h).data;
        const out = new Float32Array(w * h);
        for (let i = 0, p = 0; i < out.length; i++, p += 4) out[i] = px[p] / 255;
        state.maskCache.set(key, out);
        return out;
    }

    const inspectBar = buildInspectBar({
        node,
        storageKey: () => batNodeCacheKey(app, "bat_grade_view", node),
        hasHdr: () => !!state.sourceHdr,
        onChange: () => schedule(),
    });

    function activeSource() {
        return (inspectBar.inspect && state.sourceHdr) ? state.sourceHdr : state.source8;
    }

    // ── widget access ────────────────────────────────────────────────
    const W = (n) => node.widgets.find(w => w.name === n);
    const get = (n) => {
        const w = W(n);
        if (!w) return undefined;
        // BOOLEAN widgets store the value as bool; numeric ones as number.
        return w.value;
    };

    // ── the grade formula — must mirror bat_grade.py's _apply_grade ──
    function applyGrade() {
        const source = activeSource();
        if (!source) return;

        const bp = +get("blackpoint");
        const wp = +get("whitepoint");
        const lift = +get("lift");
        const gain = +get("gain");
        const mult = +get("multiply");
        const off  = +get("offset");
        const gamma = Math.max(+get("gamma"), 0.01);
        const clampW = !!get("clamp_white");
        const clampB = !!get("clamp_black");
        const cc = channelCoefficients(bp, wp, lift, gain, mult, off, gamma,
                                       get("lift_mode"), parseChannelGrade(get("channel_grade")));
        const [Ar, Ag, Ab] = cc.A, [Br, Bg, Bb] = cc.B, [gr, gg, gb] = cc.invG;
        const sat = cc.sat;

        // Float32, RGB interleaved (stride 3) whether it came from the JPEG or
        // the 16-bit tile. Grading in float and quantising only at the write
        // below is the whole point: an 8-bit intermediate here would collapse
        // a 16-bit source to the same 256 levels as an 8-bit one, which is
        // exactly what the old Uint8ClampedArray path did.
        const src  = source.data;
        const w    = source.width;
        const h    = source.height;
        const n    = w * h;
        const out  = ctx.createImageData(w, h);
        const dst  = out.data;
        const mask = maskFor(w, h);
        // Viewer exposure — applied after the grade, display only, never part
        // of the rendered result.
        const view = inspectBar.gain;

        for (let i = 0, p = 0, q = 0; i < n; i++, p += 3, q += 4) {
            const r0 = src[p], g0 = src[p+1], b0 = src[p+2];

            // Levels: blackpoint/whitepoint, lift/gain, multiply, offset as
            // one multiply-add (see gradeCoefficients).
            let r = r0 * Ar + Br;
            let g = g0 * Ag + Bg;
            let b = b0 * Ab + Bb;

            // pow() on negatives is NaN, so negatives skip the gamma and pass
            // through linear — clamp_black below decides whether they survive.
            // (Mirrors _apply_grade; zeroing them here made clamp_black a no-op.)
            if (gr !== 1 && r > 0) r = Math.pow(r, gr);
            if (gg !== 1 && g > 0) g = Math.pow(g, gg);
            if (gb !== 1 && b > 0) b = Math.pow(b, gb);

            // Saturation (channel switch), around Rec.709 luma, before the clamps.
            if (sat !== 1) {
                const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                r = l + (r - l) * sat; g = l + (g - l) * sat; b = l + (b - l) * sat;
            }

            if (clampW) { if (r > 1) r = 1; if (g > 1) g = 1; if (b > 1) b = 1; }
            if (clampB) { if (r < 0) r = 0; if (g < 0) g = 0; if (b < 0) b = 0; }

            // Mask gate (lerp between original and graded by mask value).
            if (mask) {
                const m = mask[i];
                const inv = 1 - m;
                r = r * m + r0 * inv;
                g = g * m + g0 * inv;
                b = b * m + b0 * inv;
            }

            if (view !== 1) { r *= view; g *= view; b *= view; }

            dst[q]   = r > 1 ? 255 : (r < 0 ? 0 : Math.round(r * 255));
            dst[q+1] = g > 1 ? 255 : (g < 0 ? 0 : Math.round(g * 255));
            dst[q+2] = b > 1 ? 255 : (b < 0 ? 0 : Math.round(b * 255));
            dst[q+3] = 255;
        }
        // Resize canvas to match preview size (only if the dimensions changed).
        if (canvas.width !== w || canvas.height !== h) {
            canvas.width = w;
            canvas.height = h;
        }
        ctx.putImageData(out, 0, 0);
        hint.style.display = "none";
    }

    // Schedule a redraw on the next animation frame (coalesces multiple
    // widget callbacks that fire in the same tick — e.g. typing in a
    // number field).
    let raf = 0;
    function schedule() {
        if (raf) return;
        raf = requestAnimationFrame(() => { raf = 0; applyGrade(); });
    }
    node._batGradeRepaint = schedule;

    // Hook each numeric / boolean widget so any change repaints the
    // preview. Done in onNodeCreated below after the widgets exist; we
    // expose the hook function on the node so the extension can call it.
    node._batGradeWatchWidgets = () => {
        for (const name of ["blackpoint", "whitepoint", "lift", "gain",
                            "multiply", "offset", "gamma",
                            "clamp_white", "clamp_black", "lift_mode", "channel_grade"]) {
            const w = W(name);
            if (!w) continue;
            const orig = w.callback;
            w.callback = function (v, ...rest) {
                try { orig?.call(this, v, ...rest); } catch (e) { console.error("[BAT] a widget callback threw:", e); }
                schedule();
            };
        }
    };

    // ── ingest helpers (called from onExecuted) ───────────────────────
    node._batGradeIngest = async (b64Image, b64Mask, hdrTile) => {
        const img = new Image();
        await new Promise((res, rej) => {
            img.onload = res; img.onerror = rej;
            img.src = `data:image/jpeg;base64,${b64Image}`;
        });
        state.sourceBitmap = img;
        // Stamp into a backing canvas so we can read pixels.
        const back = document.createElement("canvas");
        back.width = img.naturalWidth;
        back.height = img.naturalHeight;
        const bctx = back.getContext("2d", { willReadFrequently: true });
        bctx.drawImage(img, 0, 0);
        state.source8 = imageDataToSource(
            bctx.getImageData(0, 0, back.width, back.height));

        // Mask is kept as an <img> and rasterised per source size on demand,
        // because the JPEG and the high-precision tile aren't the same size.
        state.maskCache.clear();
        if (b64Mask) {
            const mimg = new Image();
            await new Promise((res, rej) => {
                mimg.onload = res; mimg.onerror = rej;
                mimg.src = `data:image/png;base64,${b64Mask}`;
            });
            state.maskImg = mimg;
        } else {
            state.maskImg = null;
        }

        // High-precision tile. Optional in every direction: the backend may
        // not have produced one, and an old browser may not be able to inflate
        // it — either way the 8-bit path above still works, so a failure here
        // only disables Inspect rather than breaking the preview.
        state.sourceHdr = null;
        if (hdrTile && hdrSupported()) {
            try {
                state.sourceHdr = await decodeHdrTile(hdrTile);
            } catch (e) {
                console.warn("[Bat_Grade] high-precision tile failed to decode:", e);
            }
        }
        inspectBar.refresh();

        // Cache for next reopen — the JPEG only. The 16-bit tile is a few
        // hundred KB and localStorage is a ~5MB origin-wide budget shared with
        // every other BAT node's thumbnail cache, so stashing it there would
        // evict the caches that actually need to survive a reload. Inspect
        // simply waits for the next run.
        _saveCachedPreview(node, { image: b64Image, mask: b64Mask || null });

        schedule();
    };

    // Restore the cached source thumbnail (and mask) on init so the
    // live preview shows something the first time the workflow opens,
    // before any Run.
    node._batGradeRestoreFromCache = () => {
        // A full-res source replayed from this session's last run beats the
        // cached thumbnail; don't decode over the top of it.
        if (batPreviewWillReplay(node)) return;
        const cached = _loadCachedPreview(node);
        if (!cached?.image) return;
        node._batGradeIngest(cached.image, cached.mask || null, null);
    };

    root.appendChild(inspectBar.el);

    const channels = buildChannelPanel({
        read: () => parseChannelGrade(get("channel_grade")),
        write: (cg) => {
            const w = W("channel_grade");
            if (!w) return;
            const v = serialiseChannelGrade(cg);
            w.value = v;
            try { w.callback?.(v); } catch (e) { console.error("[BAT] a widget callback threw:", e); }
            schedule();
            node.setDirtyCanvas?.(true, true);
        },
    });
    node._batGradeChannelsSync = channels.sync;
    root.appendChild(channels.el);
    return root;
}

app.registerExtension({
    name: "Bat_Grade",
    async beforeRegisterNodeDef(nodeType, nodeData, _app) {
        if (nodeData.name !== NODE_TYPE) return;

        // A graph reload (Ctrl+Z is one) destroys and rebuilds every node, so
        // replay the last run's preview payload into the new instance.
        batReplayLastExecution(nodeType);

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            const el = buildPreview(this);
            // Dual-mode sizing: Nodes 2.0 derives node height from
            // computeLayoutSize, so a bare addDOMWidget + this.size left the
            // node and the widget disagreeing (grey band, no resize).
            addBatDOMWidget(this, "bat_grade_preview", "bat_grade_preview", el, {
                minWidth: 360, height: 520, growable: true,
            });
            this._batGradeWatchWidgets?.();
            // channel_grade is JSON edited through the channel switch, not by hand.
            const cgw = this.widgets?.find((w) => w.name === "channel_grade");
            if (cgw) setBatWidgetHidden(this, cgw, true);
            this._batGradeChannelsSync?.();
            clampNodeSize(this, 360, 520);
            // Defer the cache restore until after node.id is finalized
            // (LiteGraph sets it as part of construction; using a 0-ms
            // setTimeout puts us at the back of the microtask queue).
            setTimeout(() => this._batGradeRestoreFromCache?.(), 0);
            return r;
        };

        // A workflow saved before `lift_mode` existed keeps its original look.
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            if (restoreLegacyLiftMode(this, info)) this._batGradeRepaint?.();
            this._batGradeChannelsSync?.();
            this._batGradeRepaint?.();
            return r;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted ? onExecuted.apply(this, arguments) : undefined;
            if (!message || !this._batGradeIngest) return r;
            const one = (v) => Array.isArray(v) ? v[0] : v;
            const img = one(message.input_image);
            const msk = one(message.input_mask);
            const hdr = one(message.hdr_tile);
            if (img) this._batGradeIngest(img, msk, hdr);
            return r;
        };
    },
});
