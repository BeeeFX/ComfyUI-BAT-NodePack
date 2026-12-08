/**
 * BAT — Bat_VideoLoader front-end.
 *
 * Replaces three declared widgets on the node with two custom ones:
 *   1. `path`        → BAT.PATH (rounded textbox + path-autocomplete popup,
 *                      mirrors Volt Loader behaviour but uses /bat/getpath)
 *   2. `start_frame` ┐
 *   3. `end_frame`   ┘ → BAT.TRIM (single dual-handle range slider that
 *                       drives the two underlying INT widgets, plus a
 *                       first-frame / last-frame preview row above)
 *
 * The underlying INT widgets are kept (and hidden from the canvas) so
 * the values still serialize and reach the back-end at execute time.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { addBatDOMWidget, clampNodeSize, vueNodesEnabled, unpinWidgetWidth } from "./bat_node_layout.js";
import { installBatPathWidget, makeBatPathWidget } from "./bat_path_widget.js";
import { batTrack } from "./bat_lifecycle.js";

const NODE_TYPE = "Bat_VideoLoader";
const PATH_ROUTE   = "/bat/getpath";
const INFO_ROUTE   = "/bat/video-info";
const FRAME_ROUTE  = "/bat/video-frame";
const STREAM_ROUTE = "/bat/video-stream";

// ─── Trim-range widget (NLE-style scrubber) ─────────────────────────────────

const PREVIEW_H    = 110;   // trim-widget thumbnail height
// Height of the <video> preview pane below the trim widget. Distinct from
// PREVIEW_H above, which is the trim strip's thumbnail height.
const VIDEO_PANE_H = 260;
const TIMELINE_H   = 28;
const CONTROLS_H   = 26;   // single row: step buttons (left) + status (right)
const PAD          = 6;
const TRIM_TOTAL_H = PREVIEW_H + TIMELINE_H + CONTROLS_H + PAD * 2 + 4;

const HANDLE_R     = 8;
const HANDLE_HIT_R = 14;
const STEP_BTN_W   = 22;
const STEP_BTN_H   = CONTROLS_H - 4;

const ACCENT_IN    = "#7ec0ee";
const ACCENT_OUT   = "#f4b860";
const TRACK_BG     = "#222";
const TRACK_FILL   = "#3a7fb6";
const PILL_BG      = "rgba(0,0,0,0.72)";
const PILL_TEXT    = "#fff";

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function formatTimecode(frame, fps) {
    if (!fps || fps <= 0) return `${frame}f`;
    const totalSec = frame / fps;
    const m = Math.floor(totalSec / 60);
    const s = totalSec - m * 60;
    const ss = s.toFixed(3).padStart(6, "0"); // e.g. "07.500"
    return `${m}:${ss}`;
}

function niceTickStep(frameCount) {
    const targetTicks = 10;
    const raw = frameCount / targetTicks;
    const steps = [1, 2, 5, 10, 20, 50, 100, 250, 500, 1000, 2500, 5000, 10000];
    for (const s of steps) if (s >= raw) return s;
    return steps[steps.length - 1];
}

function debounce(fn, ms) {
    let t = null;
    return function (...args) {
        if (t) clearTimeout(t);
        t = setTimeout(() => { t = null; fn.apply(this, args); }, ms);
    };
}

function drawPill(ctx, cx, cy, text, opts = {}) {
    const padX = opts.padX ?? 6;
    const padY = opts.padY ?? 3;
    const font = opts.font ?? "11px monospace";
    const align = opts.align ?? "center"; // "center" | "left" | "right"
    ctx.font = font;
    const w = ctx.measureText(text).width + padX * 2;
    const h = 16 + (padY - 3) * 2;
    let x = cx - w / 2;
    if (align === "left")  x = cx;
    if (align === "right") x = cx - w;
    const y = cy - h / 2;
    ctx.fillStyle = opts.bg ?? PILL_BG;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, h / 2);
    ctx.fill();
    if (opts.borderColor) {
        ctx.strokeStyle = opts.borderColor;
        ctx.lineWidth = 1;
        ctx.stroke();
    }
    ctx.fillStyle = opts.fg ?? PILL_TEXT;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x + w / 2, y + h / 2 + 0.5);
    return { x, y, w, h };
}

function drawStepButton(ctx, x, y, w, h, glyph, hot) {
    ctx.fillStyle = hot ? "#444" : "#2a2a2a";
    ctx.strokeStyle = "#555";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#ddd";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(glyph, x + w / 2, y + h / 2 + 0.5);
}

function makeTrimWidget(node, startIntWidget, endIntWidget) {
    const w = {
        name: "trim",
        type: "BAT.TRIM",
        value: null,

        // The node this widget belongs to. Looked up by walking app.graph
        // before, which is the ROOT graph — so inside a subgraph the lookup
        // failed and nudges/keys never refreshed anything.
        _batOwner: node,

        // Volatile state. start/end live on the INT widgets — single
        // source of truth that ComfyUI serialises. Not `_state`: that is
        // BaseWidget's own (store-backed) field, and the frontend's adoption
        // of this object replaced ours with it.
        _trim: {
            frameCount: 0,
            fps: 0,
            width: 0,
            height: 0,
            bitDepth: 8,
            hasAlpha: false,
            hasAudio: false,
            startImg: null,
            endImg: null,
            startImgFrame: -1,
            endImgFrame: -1,
            dragMode: null,          // "start" | "end" | "range" | null
            dragAnchor: null,        // { startAt, endAt, pointerFrame }
            lastTouched: "start",    // for keyboard nudging
            hoverFrame: null,        // for hairline + tooltip
            hoverInTimeline: false,
        },
        // _start / _end are accessors onto the INT widgets, installed by
        // bindTrimAccessors() once this object is in node.widgets — see there.

        computeSize() { return [360, TRIM_TOTAL_H]; },

        // ── Layout helpers ─────────────────────────────────────────────────
        _layout(width, y) {
            const inner = width - PAD * 2;
            const thumbGap = 8;
            const thumbW = (inner - thumbGap) / 2;
            return {
                width,
                inner,
                left: PAD,
                right: PAD + inner,
                thumbW,
                thumbGap,
                thumbY: y + PAD,
                thumbH: PREVIEW_H,
                timelineY: y + PAD + PREVIEW_H + 4,
                timelineH: TIMELINE_H,
                controlsY: y + PAD + PREVIEW_H + 4 + TIMELINE_H + 4,
                controlsH: CONTROLS_H,
            };
        },

        // Step-button hit rects (depend on layout). Returns { in:[..], out:[..] }
        // where each entry is { x, y, w, h, dir, mag }.
        _stepButtonRects(L) {
            const y = L.controlsY + (L.controlsH - STEP_BTN_H) / 2;
            const w = STEP_BTN_W, h = STEP_BTN_H;
            // IN group, then a label gap, then OUT group. Kept tight so
            // the status text on the right has room.
            const groupGap = 18;
            const inX  = L.left + 20;                       // 20px reserved for "IN" label
            const outX = inX + (w * 4) + groupGap + 26;     // 26px reserved for "OUT" label
            const buttons = [];
            ["start", "end"].forEach((which) => {
                const x0 = which === "start" ? inX : outX;
                [{ glyph: "‹‹", mag: -10 }, { glyph: "‹", mag: -1 },
                 { glyph: "›", mag: 1 }, { glyph: "››", mag: 10 }].forEach((b, i) => {
                    buttons.push({
                        x: x0 + i * w,
                        y, w, h,
                        which,
                        mag: b.mag,
                        glyph: b.glyph,
                    });
                });
            });
            return buttons;
        },

        _frameToX(frame, L) {
            const st = this._trim;
            if (st.frameCount < 2) return L.left;
            return L.left + (frame / (st.frameCount - 1)) * L.inner;
        },
        _xToFrame(x, L) {
            const st = this._trim;
            if (st.frameCount < 2) return 0;
            const t = clamp((x - L.left) / L.inner, 0, 1);
            return Math.round(t * (st.frameCount - 1));
        },

        // ── Drawing ────────────────────────────────────────────────────────
        draw(ctx, n, width, y, H) {
            this._last_w = width;
            this._last_y = y;
            const st = this._trim;
            const L = this._layout(width, y);
            if (globalThis.LiteGraph?.vueNodesMode) this._bindHoverCanvas(ctx.canvas, width, y);

            // ── Thumbnails ────────────────────────────────────────────────
            this._drawThumb(ctx, L, "start", L.left,                                st.startImg, this._start);
            this._drawThumb(ctx, L, "end",   L.left + L.thumbW + L.thumbGap,        st.endImg,   this._end);

            // ── Timeline track ────────────────────────────────────────────
            const tlMidY = L.timelineY + L.timelineH / 2;
            const trackY = tlMidY - 4;
            const trackH = 8;

            // Background track. Not drawn without a video: the hint below
            // sits where it would be, and the track used to strike through it.
            if (st.frameCount) {
                ctx.fillStyle = TRACK_BG;
                ctx.beginPath();
                ctx.roundRect(L.left, trackY, L.inner, trackH, 3);
                ctx.fill();
            }

            if (st.frameCount > 1) {
                // Tick marks
                const tickStep = niceTickStep(st.frameCount);
                ctx.strokeStyle = "#3a3a3a";
                ctx.lineWidth = 1;
                ctx.beginPath();
                for (let f = 0; f <= st.frameCount - 1; f += tickStep) {
                    const tx = this._frameToX(f, L);
                    ctx.moveTo(tx, L.timelineY + 2);
                    ctx.lineTo(tx, L.timelineY + L.timelineH - 2);
                }
                ctx.stroke();

                // Selected band
                const sx = this._frameToX(this._start, L);
                const ex = this._frameToX(this._end, L);
                ctx.fillStyle = TRACK_FILL;
                ctx.fillRect(sx, trackY, Math.max(0, ex - sx), trackH);

                // Hover hairline
                if (st.hoverFrame != null && st.dragMode == null) {
                    const hx = this._frameToX(st.hoverFrame, L);
                    ctx.strokeStyle = "#888";
                    ctx.setLineDash([2, 3]);
                    ctx.beginPath();
                    ctx.moveTo(hx, L.timelineY);
                    ctx.lineTo(hx, L.timelineY + L.timelineH);
                    ctx.stroke();
                    ctx.setLineDash([]);
                    drawPill(
                        ctx, hx, L.timelineY - 10,
                        `f ${st.hoverFrame} · ${formatTimecode(st.hoverFrame, st.fps)}`,
                        { font: "10px monospace" }
                    );
                }

                // Handles
                this._drawHandle(ctx, sx, tlMidY, "start", ACCENT_IN);
                this._drawHandle(ctx, ex, tlMidY, "end",   ACCENT_OUT);

                // Drag tooltip
                if (st.dragMode === "start") {
                    drawPill(
                        ctx, sx, L.timelineY - 14,
                        `IN  f ${this._start} · ${formatTimecode(this._start, st.fps)}`,
                        { font: "11px monospace", borderColor: ACCENT_IN }
                    );
                } else if (st.dragMode === "end") {
                    drawPill(
                        ctx, ex, L.timelineY - 14,
                        `OUT  f ${this._end} · ${formatTimecode(this._end, st.fps)}`,
                        { font: "11px monospace", borderColor: ACCENT_OUT }
                    );
                } else if (st.dragMode === "range") {
                    const cx = (sx + ex) / 2;
                    const dur = this._end - this._start;
                    drawPill(
                        ctx, cx, L.timelineY - 14,
                        `${dur + 1}f · ${formatTimecode(dur + 1, st.fps)}`,
                        { font: "11px monospace", borderColor: "#aaa" }
                    );
                }
            } else if (!st.frameCount) {
                ctx.fillStyle = "#888";
                ctx.font = "11px sans-serif";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText("enter a video path to enable trim", L.left + L.inner / 2, tlMidY);
            }

            // ── Step buttons + group labels (single row) ──────────────────
            const ctlMidY = L.controlsY + L.controlsH / 2;
            const rects = this._stepButtonRects(L);
            for (const b of rects) {
                drawStepButton(ctx, b.x, b.y, b.w, b.h, b.glyph, false);
            }
            ctx.font = "10px sans-serif";
            ctx.textBaseline = "middle";
            ctx.textAlign = "left";
            ctx.fillStyle = ACCENT_IN;
            ctx.fillText("IN", rects[0].x - 18, ctlMidY);
            ctx.fillStyle = ACCENT_OUT;
            ctx.fillText("OUT", rects[4].x - 24, ctlMidY);

            // ── Status text on the same row, right-aligned ────────────────
            const selFrames = (this._end - this._start + 1) | 0;
            const stride = Math.max(1, this._strideValue());
            const outFrames = Math.ceil(selFrames / stride);
            const secs = st.fps > 0 ? (selFrames / st.fps) : 0;
            const parts = [];
            if (stride > 1) {
                parts.push(`${selFrames}f →${outFrames}f`);
                parts.push(`÷${stride}`);
            } else {
                parts.push(`${selFrames}f`);
            }
            if (st.fps > 0) parts.push(`${secs.toFixed(2)}s`);
            if (st.fps > 0) parts.push(`${st.fps.toFixed(2)}fps`);
            if (st.width && st.height) parts.push(`${st.width}×${st.height}`);
            // What the load will actually yield. Worth the pixels: whether a
            // .mov is 8- or 10-bit, and whether it has alpha or audio, decides
            // which outputs are worth wiring up, and it is invisible otherwise.
            if (st.bitDepth > 8) parts.push(`${st.bitDepth}-bit`);
            if (st.hasAlpha) parts.push("alpha");
            if (st.hasAudio) parts.push("audio");
            ctx.fillStyle = "#aab";
            ctx.font = "11px sans-serif";
            ctx.textAlign = "right";
            ctx.textBaseline = "middle";
            // No video: "0f" says nothing.
            if (st.frameCount) ctx.fillText(parts.join("  ·  "), L.right, ctlMidY);
        },

        // Resolve the select_every_nth widget's current value (if the node
        // declares one). Falls back to 1 so existing workflows still work.
        _strideValue() {
            const w = node?.widgets?.find(w => w.name === "select_every_nth");
            return (w?.value | 0) || 1;
        },

        _drawThumb(ctx, L, label, x, img, frameIdx) {
            const st = this._trim;
            const y = L.thumbY, tw = L.thumbW, th = L.thumbH;
            ctx.fillStyle = "#0e0e0e";
            ctx.fillRect(x, y, tw, th);
            if (img && img.complete && img.naturalWidth) {
                const r = Math.min(tw / img.naturalWidth, th / img.naturalHeight);
                const dw = img.naturalWidth * r;
                const dh = img.naturalHeight * r;
                ctx.drawImage(img, x + (tw - dw) / 2, y + (th - dh) / 2, dw, dh);
            } else {
                ctx.fillStyle = "#666";
                ctx.font = "11px sans-serif";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(st.frameCount ? "…" : "no video", x + tw / 2, y + th / 2);
            }
            ctx.strokeStyle = "#000";
            ctx.lineWidth = 1;
            ctx.strokeRect(x + 0.5, y + 0.5, tw - 1, th - 1);

            // IN/OUT badge top-left
            const accent = label === "start" ? ACCENT_IN : ACCENT_OUT;
            const badge = label === "start" ? "IN" : "OUT";
            drawPill(ctx, x + 16, y + 10, badge, {
                font: "10px sans-serif",
                bg: accent,
                fg: "#000",
                padX: 5, padY: 2,
            });

            // Frame + timecode pills bottom-left. Not without a video: the
            // OUT thumbnail read "f -1 / -1f" (end_frame -1 = "to the end").
            if (!st.frameCount) return;
            const pillY1 = y + th - 22;
            const pillY2 = y + th - 6;
            drawPill(ctx, x + 6, pillY1, `f ${frameIdx}`, {
                font: "11px monospace", align: "left", padX: 6, padY: 3,
            });
            drawPill(ctx, x + 6, pillY2, formatTimecode(frameIdx, st.fps), {
                font: "11px monospace", align: "left", padX: 6, padY: 3,
            });
        },

        _drawHandle(ctx, x, y, which, accent) {
            const st = this._trim;
            const active = st.dragMode === which;
            const focused = st.lastTouched === which;
            // Focus ring (last-touched handle)
            if (focused) {
                ctx.fillStyle = accent + "55"; // 33% alpha
                ctx.beginPath();
                ctx.arc(x, y, HANDLE_R + 3, 0, Math.PI * 2);
                ctx.fill();
            }
            ctx.fillStyle = active ? accent : "#ddd";
            ctx.strokeStyle = "#000";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(x, y, HANDLE_R, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            // Center dot
            ctx.fillStyle = accent;
            ctx.beginPath();
            ctx.arc(x, y, 2.5, 0, Math.PI * 2);
            ctx.fill();
        },

        // ── Hover ──────────────────────────────────────────────────────────
        // Point the hover state (hairline, tooltip, and the frame the I / O
        // keys set) at widget-local (lx, ly) on layout L. True when it moved.
        _hoverAt(lx, ly, L) {
            const st = this._trim;
            const inTL = ly >= L.timelineY - 4 && ly <= L.timelineY + L.timelineH + 4;
            const newHover = (inTL && st.frameCount > 1) ? this._xToFrame(lx, L) : null;
            if (newHover === st.hoverFrame && inTL === st.hoverInTimeline) return false;
            st.hoverFrame = newHover;
            st.hoverInTimeline = inTL;
            return true;
        },

        // Nodes 2.0 only. WidgetLegacy.vue forwards a press and its drag to
        // mouse(), but never a plain hover move, so the hairline and the I / O
        // keys were dead there. The ctx.canvas handed to draw() IS that
        // component's own <canvas>, so listen on it directly — in the same
        // widget-local pixels draw() used (it paints at the CSS size; offsetX
        // is in the element's own, untransformed, box).
        //
        // One entry per element: the widget can be drawn by two components at
        // once (the node and the parameters panel), each with its own width,
        // and a remount hands over a fresh <canvas>. Detached ones are
        // released here; the rest on node removal (_unbindHover).
        _bindHoverCanvas(el, width, y) {
            if (!el || typeof el.addEventListener !== "function") return;
            const bound = (this._hoverEls ||= new Map());
            for (const [old, entry] of bound) {
                if (old !== el && old.isConnected === false) {
                    entry.off();
                    bound.delete(old);
                }
            }
            const known = bound.get(el);
            if (known) { known.width = width; known.y = y; return; }
            const entry = { width, y };
            const self = this;
            const move = (e) => {
                // A press is a drag, and mouse() owns those.
                if (e.buttons || self._trim.dragMode != null) return;
                const L = self._layout(entry.width, entry.y);
                if (self._hoverAt(e.offsetX, e.offsetY, L)) redrawTrim(self._batOwner, self);
            };
            const leave = () => {
                const L = self._layout(entry.width, entry.y);
                if (self._hoverAt(-1, -1e9, L)) redrawTrim(self._batOwner, self);
            };
            el.addEventListener("pointermove", move);
            el.addEventListener("pointerleave", leave);
            entry.off = () => {
                el.removeEventListener("pointermove", move);
                el.removeEventListener("pointerleave", leave);
            };
            bound.set(el, entry);
        },

        _unbindHover() {
            for (const entry of this._hoverEls?.values() || []) entry.off();
            this._hoverEls?.clear();
        },

        // ── Mouse / wheel ──────────────────────────────────────────────────
        mouse(event, pos, n) {
            const st = this._trim;
            const width = this._last_w || n.size[0];
            const y0 = this._last_y || 0;
            const L = this._layout(width, y0);
            // Nodes 2.0 paints this widget into its own canvas at y=1 and hands
            // `pos` in THAT canvas's coordinates (WidgetLegacy.vue: processWidgetClick
            // on down, pointer.onDrag on move). The clientX -> graph arithmetic
            // below is relative to node.pos, i.e. off by wherever the widget sits
            // inside the node, so under 2.0 `pos` is the truth.
            const vue = !!globalThis.LiteGraph?.vueNodesMode;

            // Translate clientX → widget-local-X (consistent across versions).
            const canvasEl = app.canvas.canvas;
            const rect = canvasEl.getBoundingClientRect();
            const scale = app.canvas.ds.scale;
            const off = app.canvas.ds.offset;
            const widgetOriginGraphX = n.pos[0];
            const widgetOriginGraphY = n.pos[1];
            const clientToWidgetX = (cx) => (cx - rect.left) / scale - off[0] - widgetOriginGraphX;
            const clientToGraphY  = (cy) => (cy - rect.top)  / scale - off[1] - widgetOriginGraphY;
            const localX = (e) => (vue || e.clientX == null) ? pos[0] : clientToWidgetX(e.clientX);
            const localY = (e) => (vue || e.clientY == null) ? pos[1] : clientToGraphY(e.clientY);

            // Hover (pointermove with no drag) — only updates hover state.
            const isMove = event.type === "pointermove" || event.type === "mousemove";
            const isDown = event.type === "pointerdown" || event.type === "mousedown" || event.type === "down";
            const isWheel = event.type === "wheel";

            // Nodes 2.0: the drag's moves and its release come back through
            // here — listeners on app.canvas.canvas never see them, because
            // the node is DOM on top of that canvas and WidgetLegacy captures
            // the pointer.
            if (vue && st.dragMode != null) {
                if (isMove) { st.dragApply?.(pos[0]); return true; }
                if (event.type === "pointerup" || event.type === "pointercancel") {
                    st.dragEnd?.();
                    return true;
                }
            }

            if (isMove && st.dragMode == null) {
                if (this._hoverAt(localX(event), localY(event), L)) redrawTrim(n, this);
                return false;
            }

            // Mouse wheel — nudge nearest handle if pointer is over the timeline.
            if (isWheel && st.frameCount > 1) {
                const lx = localX(event);
                const sx = this._frameToX(this._start, L);
                const ex = this._frameToX(this._end, L);
                const nearStart = Math.abs(lx - sx) <= HANDLE_HIT_R;
                const nearEnd   = Math.abs(lx - ex) <= HANDLE_HIT_R;
                if (nearStart || nearEnd) {
                    const which = nearStart && (!nearEnd || Math.abs(lx - sx) < Math.abs(lx - ex)) ? "start" : "end";
                    const sign = event.deltaY < 0 ? +1 : -1;
                    const mag = event.shiftKey ? 10 : 1;
                    nudgeHandle(this, which, sign * mag);
                    if (event.preventDefault) event.preventDefault();
                    return true;
                }
                return false;
            }

            if (!isDown) return false;
            if (st.frameCount < 2) return false;

            const lx = localX(event);
            const ly = localY(event);

            // 1. Step buttons
            for (const b of this._stepButtonRects(L)) {
                if (lx >= b.x && lx <= b.x + b.w && ly >= b.y && ly <= b.y + b.h) {
                    nudgeHandle(this, b.which, b.mag);
                    return true;
                }
            }

            // 2 / 3 / 4 / 5. Timeline-band interactions (broad y check)
            const tlBand = ly >= L.timelineY - 6 && ly <= L.timelineY + L.timelineH + 6;
            if (!tlBand) return false;

            const sx = this._frameToX(this._start, L);
            const ex = this._frameToX(this._end, L);
            const dStart = Math.abs(lx - sx);
            const dEnd   = Math.abs(lx - ex);

            let mode;
            if (dStart <= HANDLE_HIT_R && dStart <= dEnd) {
                mode = "start";
            } else if (dEnd <= HANDLE_HIT_R) {
                mode = "end";
            } else if (lx > sx && lx < ex) {
                mode = "range";
                st.dragAnchor = {
                    startAt: this._start,
                    endAt: this._end,
                    pointerFrame: this._xToFrame(lx, L),
                };
            } else {
                // Outside selected band — snap nearest handle to click then drag it
                mode = dStart < dEnd ? "start" : "end";
                const f = this._xToFrame(lx, L);
                if (mode === "start") this._start = Math.min(f, this._end);
                else                  this._end   = Math.max(f, this._start);
            }
            st.dragMode = mode;
            st.lastTouched = mode === "range" ? st.lastTouched : mode;
            redrawTrim(n, this);

            const self = this;
            const applyAt = (xLocal) => {
                const f = self._xToFrame(xLocal, L);
                if (st.dragMode === "start") {
                    self._start = Math.min(f, self._end);
                } else if (st.dragMode === "end") {
                    self._end = Math.max(f, self._start);
                } else if (st.dragMode === "range" && st.dragAnchor) {
                    const a = st.dragAnchor;
                    const dur = a.endAt - a.startAt;
                    const delta = f - a.pointerFrame;
                    let ns = clamp(a.startAt + delta, 0, st.frameCount - 1 - dur);
                    self._start = ns;
                    self._end = ns + dur;
                }
                redrawTrim(n, self);
                syncPreviewRange(n);
                // Live thumbnail refresh while dragging (debounced).
                if (st.dragMode === "start" || st.dragMode === "range") debouncedFetchStart(n);
                if (st.dragMode === "end"   || st.dragMode === "range") debouncedFetchEnd(n);
            };

            const onMove = (e) => applyAt(clientToWidgetX(e.clientX));
            let ended = false;
            const cleanup = () => {
                // Twice under 2.0 (WidgetLegacy's release, then the window
                // backstop); the second is a no-op.
                if (ended) return;
                ended = true;
                st.dragApply = st.dragEnd = null;
                canvasEl.removeEventListener("pointermove", onMove, true);
                canvasEl.removeEventListener("pointerup",   onUp,   true);
                canvasEl.removeEventListener("pointercancel", onUp, true);
                window.removeEventListener("pointerup", onUp, true);
                window.removeEventListener("mouseup",   onUp, true);
                window.removeEventListener("blur",      onUp);
                st.dragMode = null;
                st.dragAnchor = null;
                fetchFrame(n, "start");
                fetchFrame(n, "end");
                syncPreviewRange(n);
                redrawTrim(n, self);
            };
            const onUp = () => cleanup();
            if (vue) {
                st.dragApply = applyAt;
                st.dragEnd = cleanup;
            } else {
                canvasEl.addEventListener("pointermove",   onMove, true);
                canvasEl.addEventListener("pointerup",     onUp,   true);
                canvasEl.addEventListener("pointercancel", onUp,   true);
            }
            window.addEventListener("pointerup", onUp, true);
            window.addEventListener("mouseup",   onUp, true);
            window.addEventListener("blur",      onUp);
            return true;
        },
    };

    return w;
}

// Debounced thumbnail fetchers (per-node — cheap closures created once
// here, scoped to fetchFrame keyed by node identity is fine because
// fetchFrame already short-circuits when the requested frame matches the
// cached one).
const debouncedFetchStart = debounce((n) => fetchFrame(n, "start"), 180);
const debouncedFetchEnd   = debounce((n) => fetchFrame(n, "end"),   180);

// Commit a frame change driven by something other than mouse drag (step
// buttons, wheel, keyboard). Clamps, writes through, focuses the handle,
// refreshes the canvas, and triggers a debounced thumb refresh.
function commitFrame(widget, which, newFrame) {
    const st = widget._trim;
    const f = clamp(newFrame | 0, 0, Math.max(0, st.frameCount - 1));
    if (which === "start") widget._start = Math.min(f, widget._end);
    else                   widget._end   = Math.max(f, widget._start);
    st.lastTouched = which;
}

function nudgeHandle(widget, which, delta) {
    const cur = which === "start" ? widget._start : widget._end;
    commitFrame(widget, which, cur + delta);
    // We don't have the node reference here cheaply; the widget is drawn
    // again on next dirty — find the node by walking app.graph._nodes.
    const node = findNodeForWidget(widget);
    if (node) {
        redrawTrim(node, widget);
        syncPreviewRange(node);
        if (which === "start") debouncedFetchStart(node);
        else                   debouncedFetchEnd(node);
    }
}

function findNodeForWidget(widget) {
    if (widget?._batOwner) return widget._batOwner;
    const nodes = app.canvas?.graph?._nodes || app.graph?._nodes || [];
    for (const n of nodes) {
        if (n.widgets && n.widgets.includes(widget)) return n;
    }
    return null;
}

// Repaint the trim widget in whichever renderer draws it. Nodes 2.0 paints it
// into its own small canvas and repaints only on triggerDraw (WidgetLegacy.vue);
// setDirtyCanvas redraws the graph canvas, which no longer draws it — so an
// async thumbnail, the info lookup or a drag left the widget frozen.
function redrawTrim(node, trimW) {
    node?.setDirtyCanvas?.(true, true);
    trimW?.triggerDraw?.();
}

// Install `_start` / `_end` — accessors onto the INT widgets — on the trim
// widget that is actually IN node.widgets. The frontend adopts a plain-object
// widget on insertion (widgetMap.ts adoptConcreteWidget), and its descriptor
// merge keeps BaseWidget's copy of each field, which for a getter is the value
// it returned at that moment. Written into the object literal, _start/_end
// froze at insertion: the slider moved a private number and start_frame /
// end_frame — what actually loads — never changed.
function bindTrimAccessors(w, startIntWidget, endIntWidget) {
    Object.defineProperties(w, {
        _start: { configurable: true,
                  get() { return startIntWidget.value | 0; },
                  set(v) { startIntWidget.value = v | 0; } },
        _end:   { configurable: true,
                  get() { return endIntWidget.value | 0; },
                  set(v) { endIntWidget.value = v | 0; } },
    });
    return w;
}

// Push the trim widget's current state into the preview's playback range.
// Cheap: only seeks when the current time falls outside the new window.
function syncPreviewRange(node) {
    const preview = node?._batPreview;
    if (!preview) return;
    const trim = node.widgets.find(w => w.type === "BAT.TRIM");
    if (!trim) return;
    preview.setRange(trim._start, trim._end, trim._trim.fps);
}

// ─── Loading / preview fetching ─────────────────────────────────────────────

async function fetchVideoInfo(node) {
    const pathW = node.widgets.find(w => w.name === "path");
    const trimW = node.widgets.find(w => w.name === "trim");
    if (!pathW || !trimW || !pathW.value) return;

    // Sequence guard. This function WRITES trimW._start/_end, which are setters
    // onto the real start_frame/end_frame widgets — so a slow response for a
    // previously-selected file could land after the artist picked a new file (or
    // typed new trim values) and silently overwrite them with the old clip's
    // clamp. Stamp each call and let only the newest one apply; also re-check the
    // path hasn't changed under us before touching anything.
    const seq = (node._batInfoSeq = (node._batInfoSeq || 0) + 1);
    const pathAtRequest = pathW.value;
    if (node._batInfoAbort) { try { node._batInfoAbort.abort(); } catch (_) {} }
    const ac = (typeof AbortController === "function") ? new AbortController() : null;
    node._batInfoAbort = ac;

    try {
        const r = await fetch(
            api.apiURL(`${INFO_ROUTE}?path=${encodeURIComponent(pathAtRequest)}`),
            ac ? { signal: ac.signal } : undefined,
        );
        const info = await r.json();
        // Superseded by a newer lookup, or the artist changed the path — drop it.
        if (seq !== node._batInfoSeq || pathW.value !== pathAtRequest) return;
        if (!info.ok) { console.warn("[Bat] video-info:", info.error); return; }
        const st = trimW._trim;
        st.frameCount = info.frame_count | 0;
        st.fps = info.fps || 0;
        st.width = info.width | 0;
        st.height = info.height | 0;
        st.bitDepth = info.bit_depth | 0 || 8;
        st.hasAlpha = !!info.has_alpha;
        st.hasAudio = !!info.has_audio;
        // Clamp existing start/end into the new range. If the stored end
        // is -1 (default sentinel: "play to the last frame"), snap it to
        // the last frame so the slider reflects the actual range used at
        // execute time.
        if (trimW._end < 0 || trimW._end >= st.frameCount) trimW._end = st.frameCount - 1;
        // A start past the end becomes the LAST frame, which is what the
        // backend loads for it; resetting it to 0 showed a 0-11 trim while the
        // run returned frame 11 only.
        if (trimW._start < 0) trimW._start = 0;
        else if (trimW._start >= st.frameCount) trimW._start = st.frameCount - 1;
        if (trimW._end < trimW._start) trimW._end = trimW._start;
        // Force thumbnail refresh (file may have changed under us).
        st.startImg = null; st.endImg = null;
        st.startImgFrame = -1; st.endImgFrame = -1;
        // Push to the preview widget too.
        if (node._batPreview) {
            node._batPreview.setSource(api.apiURL(`${STREAM_ROUTE}?path=${encodeURIComponent(pathW.value)}`));
            node._batPreview.setRange(trimW._start, trimW._end, st.fps);
        }
        redrawTrim(node, trimW);
        fetchFrame(node, "start");
        fetchFrame(node, "end");
    } catch (e) {
        if (e && e.name === "AbortError") return;   // expected on supersede
        console.warn("[Bat] video-info fetch failed:", e);
    } finally {
        if (node._batInfoAbort === ac) node._batInfoAbort = null;
    }
}

function fetchFrame(node, which) {
    const pathW = node.widgets.find(w => w.name === "path");
    const trimW = node.widgets.find(w => w.name === "trim");
    if (!pathW?.value || !trimW) return;
    const st = trimW._trim;
    const frame = which === "start" ? trimW._start : trimW._end;
    if (frame < 0) return;
    if (which === "start" && st.startImgFrame === frame) return;
    if (which === "end" && st.endImgFrame === frame) return;

    // Same supersede guard fetchVideoInfo uses, for the same reason — an
    // <img> load can't be aborted, so a thumbnail requested for the previous
    // clip can still arrive after the artist has typed a new path and paint
    // the OLD frame onto the NEW file's slider, where it stays until something
    // else invalidates it. Stamp the request and re-check the path on arrival.
    //
    // One counter PER endpoint: fetchVideoInfo fires start and end back to
    // back, so a single shared counter would have the end request supersede
    // the start one every time and the start thumbnail would never paint.
    const pathAtRequest = pathW.value;
    const seqs = (node._batFrameSeq ||= { start: 0, end: 0 });
    const seq = (seqs[which] = seqs[which] + 1);

    const url = api.apiURL(
        `${FRAME_ROUTE}?path=${encodeURIComponent(pathAtRequest)}&frame=${frame}&max_w=320`
    );
    const img = new Image();
    img.onload = () => {
        if (seq !== seqs[which] || pathW.value !== pathAtRequest) return;
        if (which === "start") { st.startImg = img; st.startImgFrame = frame; }
        else                   { st.endImg = img;   st.endImgFrame = frame; }
        redrawTrim(node, trimW);
    };
    img.onerror = () => {};
    img.src = url;
}

// ─── Preview widget (HTML5 <video> with transport) ──────────────────────────
//
// Returns { element, setSource, setRange, dispose } — attached to the node
// via node.addDOMWidget. The browser handles decoding so playback is smooth
// natively. setRange clamps current playback into [startFrame, endFrame] and
// loops there; the underlying <video> still has the full file loaded so
// seeking within the trim window is instant.

function makePreviewWidget() {
    const css = (el, s) => Object.assign(el.style, s);

    const root = document.createElement("div");
    css(root, {
        display: "flex", flexDirection: "column",
        background: "#0a0a0a", border: "1px solid #2a2a2a",
        borderRadius: "4px", overflow: "hidden",
        fontFamily: "monospace", color: "#ddd",
        width: "100%", height: "100%",
        boxSizing: "border-box",
    });

    const videoWrap = document.createElement("div");
    css(videoWrap, {
        flex: "1 1 auto", minHeight: "0",
        display: "flex", alignItems: "center", justifyContent: "center",
        background: "#000",
    });
    const video = document.createElement("video");
    css(video, {
        maxWidth: "100%", maxHeight: "100%",
        width: "auto", height: "100%",
        outline: "none", display: "block",
    });
    video.preload = "auto";
    video.muted = true;
    video.playsInline = true;
    videoWrap.appendChild(video);

    // ── Scrubber row ───────────────────────────────────────────────────────
    const scrubRow = document.createElement("div");
    css(scrubRow, {
        display: "flex", alignItems: "center", gap: "10px",
        padding: "6px 10px", background: "#141414",
        fontSize: "11px",
    });
    const scrubber = document.createElement("div");
    css(scrubber, {
        flex: "1 1 auto", height: "6px", background: "#2a2a2a",
        borderRadius: "3px", position: "relative", cursor: "pointer",
    });
    const scrubFill = document.createElement("div");
    css(scrubFill, {
        position: "absolute", left: "0", top: "0", bottom: "0",
        background: "#3a7fb6", borderRadius: "3px", width: "0%",
    });
    const scrubKnob = document.createElement("div");
    css(scrubKnob, {
        position: "absolute", top: "50%", left: "0",
        width: "10px", height: "10px", marginLeft: "-5px", marginTop: "-5px",
        background: "#ddd", border: "1px solid #000", borderRadius: "50%",
    });
    scrubber.append(scrubFill, scrubKnob);

    const timeText = document.createElement("span");
    css(timeText, { opacity: "0.85", fontVariantNumeric: "tabular-nums",
                    whiteSpace: "nowrap", minWidth: "120px", textAlign: "right" });
    timeText.textContent = "0:00.000 / 0:00.000";
    scrubRow.append(scrubber, timeText);

    // ── Transport row ──────────────────────────────────────────────────────
    const transportRow = document.createElement("div");
    css(transportRow, {
        display: "flex", alignItems: "center", gap: "4px",
        padding: "4px 10px 8px", background: "#141414",
        justifyContent: "center",
    });
    function btn(glyph, title, opts = {}) {
        const b = document.createElement("button");
        b.textContent = glyph;
        b.title = title;
        css(b, {
            background: "#2a2a2a", color: "#ddd", border: "1px solid #444",
            borderRadius: "3px", padding: "3px 8px", cursor: "pointer",
            fontSize: opts.big ? "14px" : "12px", lineHeight: "1",
            minWidth: opts.big ? "36px" : "26px",
            fontFamily: "inherit",
        });
        b.onmouseover = () => b.style.background = "#3a3a3a";
        b.onmouseout  = () => b.style.background = (b.dataset.on === "true") ? "#3a7fb6" : "#2a2a2a";
        b.onmousedown = (e) => e.stopPropagation();  // don't let ComfyUI start a node-drag
        return b;
    }
    const skipBackBig = btn("‹‹", "Jump -10 frames");
    const skipBack    = btn("‹",  "Previous frame");
    const playBtn     = btn("▶",  "Play / Pause", { big: true });
    const skipFwd     = btn("›",  "Next frame");
    const skipFwdBig  = btn("››", "Jump +10 frames");
    const loopBtn     = btn("⟳",  "Loop");
    loopBtn.dataset.on = "true";
    loopBtn.style.background = "#3a7fb6";
    transportRow.append(skipBackBig, skipBack, playBtn, skipFwd, skipFwdBig, loopBtn);

    root.append(videoWrap, scrubRow, transportRow);

    // ── Behaviour ──────────────────────────────────────────────────────────
    const state = { startFrame: 0, endFrame: 0, fps: 24, loop: true };

    const frameToSec = (f) => f / Math.max(0.001, state.fps);
    const fmt = (t) => {
        if (!isFinite(t) || t < 0) t = 0;
        const m = Math.floor(t / 60);
        const ss = (t - m * 60).toFixed(3).padStart(6, "0");
        return `${m}:${ss}`;
    };

    function paint() {
        const sStart = frameToSec(state.startFrame);
        const sEnd   = frameToSec(state.endFrame + 1);
        const dur    = Math.max(0.001, sEnd - sStart);
        const cur    = clamp(video.currentTime - sStart, 0, dur);
        const pct    = (cur / dur) * 100;
        scrubFill.style.width = pct + "%";
        scrubKnob.style.left  = pct + "%";
        timeText.textContent  = `${fmt(cur)} / ${fmt(dur)}`;
    }

    let raf = null;
    function tick() {
        const sStart = frameToSec(state.startFrame);
        const sEnd   = frameToSec(state.endFrame + 1);
        if (!video.paused) {
            if (video.currentTime >= sEnd) {
                if (state.loop) {
                    video.currentTime = sStart;
                } else {
                    video.pause();
                    video.currentTime = sEnd - 1 / 1000;
                }
            }
        }
        paint();
        if (!video.paused) raf = requestAnimationFrame(tick);
    }
    function startTick() {
        if (raf) cancelAnimationFrame(raf);
        raf = requestAnimationFrame(tick);
    }
    function stopTick() {
        if (raf) cancelAnimationFrame(raf);
        raf = null;
        paint();
    }

    video.addEventListener("play",  () => { playBtn.textContent = "⏸"; startTick(); });
    video.addEventListener("pause", () => { playBtn.textContent = "▶"; stopTick(); });
    video.addEventListener("seeked", paint);
    video.addEventListener("loadedmetadata", () => {
        try { video.currentTime = frameToSec(state.startFrame); } catch {}
        paint();
    });

    playBtn.onclick = () => {
        const sStart = frameToSec(state.startFrame);
        const sEnd   = frameToSec(state.endFrame + 1);
        if (video.paused) {
            if (video.currentTime >= sEnd - 0.001 || video.currentTime < sStart) {
                video.currentTime = sStart;
            }
            video.play().catch(() => {});
        } else {
            video.pause();
        }
    };

    function step(deltaFrames) {
        video.pause();
        const sStart = frameToSec(state.startFrame);
        const sEnd   = frameToSec(state.endFrame);
        const next = clamp(video.currentTime + deltaFrames / state.fps, sStart, sEnd);
        video.currentTime = next;
    }
    skipBack.onclick    = () => step(-1);
    skipFwd.onclick     = () => step(+1);
    skipBackBig.onclick = () => step(-10);
    skipFwdBig.onclick  = () => step(+10);

    loopBtn.onclick = () => {
        const next = loopBtn.dataset.on !== "true";
        loopBtn.dataset.on = String(next);
        loopBtn.style.background = next ? "#3a7fb6" : "#2a2a2a";
        state.loop = next;
    };

    // Scrubber drag
    function seekFromClient(clientX) {
        const rect = scrubber.getBoundingClientRect();
        const t = clamp((clientX - rect.left) / rect.width, 0, 1);
        const sStart = frameToSec(state.startFrame);
        const sEnd   = frameToSec(state.endFrame + 1);
        // sEnd is the EXCLUSIVE end of the trim range — the start of the frame
        // after the last one — so dragging the knob fully right used to seek a
        // frame past the range (and past `duration` on an untrimmed clip, where
        // the browser clamps to whatever it has). Land mid-last-frame instead,
        // which is the frame the artist is asking to see.
        const last = frameToSec(state.endFrame) + 0.5 / Math.max(0.001, state.fps);
        video.currentTime = Math.min(sStart + t * (sEnd - sStart), last);
    }
    scrubber.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        const wasPaused = video.paused;
        video.pause();
        try { scrubber.setPointerCapture(e.pointerId); } catch {}
        seekFromClient(e.clientX);
        const onMove = (ev) => seekFromClient(ev.clientX);
        const onUp = () => {
            scrubber.removeEventListener("pointermove", onMove);
            scrubber.removeEventListener("pointerup", onUp);
            scrubber.removeEventListener("pointercancel", onUp);
            if (!wasPaused) video.play().catch(() => {});
        };
        scrubber.addEventListener("pointermove", onMove);
        scrubber.addEventListener("pointerup", onUp);
        scrubber.addEventListener("pointercancel", onUp);
    });

    let currentSrc = null;
    return {
        element: root,
        get videoElement() { return video; },

        setSource(url) {
            if (url === currentSrc) return;
            currentSrc = url;
            video.pause();
            video.src = url;
            video.load();
        },

        setRange(startFrame, endFrame, fps) {
            state.startFrame = startFrame | 0;
            state.endFrame   = endFrame | 0;
            state.fps        = fps && fps > 0 ? fps : 24;
            const sStart = frameToSec(state.startFrame);
            const sEnd   = frameToSec(state.endFrame + 1);
            if (video.readyState >= 1) {
                if (video.currentTime < sStart || video.currentTime >= sEnd) {
                    try { video.currentTime = sStart; } catch {}
                }
            }
            paint();
        },

        dispose() {
            stopTick();
            video.pause();
            video.src = "";
        },
    };
}

// ─── Global keyboard shortcuts ──────────────────────────────────────────────
// When a Bat_VideoLoader node is the (only) selected node, arrow keys and
// a few NLE-style bindings nudge / snap the trim handles. Skipped when the
// active focus target is an input/textarea so the path popup keeps working.
//
// Capture phase, so a handled key goes no further. ComfyUI's own keybinding
// handler is a bubble-phase listener on this same window, which a bubble-phase
// stopPropagation here cannot reach — and it binds a bare "." to Fit View, so
// nudging the handle by one frame also re-framed the whole canvas.

function selectedTrimWidget() {
    const sel = app.canvas?.selected_nodes;
    if (!sel) return null;
    const ids = Object.keys(sel);
    if (ids.length !== 1) return null;
    const n = sel[ids[0]];
    if (!n || n.type !== NODE_TYPE || !n.widgets) return null;
    return n.widgets.find(w => w.type === "BAT.TRIM") || null;
}

window.addEventListener("keydown", (e) => {
    const tag = e.target?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.target?.isContentEditable) return;
    // Chords belong to the app: with one Video Loader selected, Ctrl+, (core
    // Settings) and Ctrl+O (Open Workflow) used to land here as "," / "o" and
    // be swallowed.
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tw = selectedTrimWidget();
    if (!tw) return;
    const st = tw._trim;
    if (st.frameCount < 2) return;

    const mag = e.shiftKey ? 10 : 1;
    let handled = true;
    switch (e.key) {
        case "ArrowLeft":  nudgeHandle(tw, st.lastTouched, -mag); break;
        case "ArrowRight": nudgeHandle(tw, st.lastTouched, +mag); break;
        case ",":          nudgeHandle(tw, st.lastTouched, -1);   break;
        case ".":          nudgeHandle(tw, st.lastTouched, +1);   break;
        case "Home":       commitFrame(tw, st.lastTouched, 0); finalize(); break;
        case "End":        commitFrame(tw, st.lastTouched, st.frameCount - 1); finalize(); break;
        // I / O only mean something with the pointer over the timeline;
        // otherwise let the key through instead of eating it.
        case "i": case "I":
            if (st.hoverFrame != null) { commitFrame(tw, "start", st.hoverFrame); finalize("start"); }
            else handled = false;
            break;
        case "o": case "O":
            if (st.hoverFrame != null) { commitFrame(tw, "end", st.hoverFrame); finalize("end"); }
            else handled = false;
            break;
        default: handled = false;
    }
    if (handled) { e.preventDefault(); e.stopPropagation(); }

    function finalize(only) {
        const node = findNodeForWidget(tw);
        if (!node) return;
        redrawTrim(node, tw);
        if (!only || only === "start") debouncedFetchStart(node);
        if (!only || only === "end")   debouncedFetchEnd(node);
    }
}, true);

// ─── Extension hook ─────────────────────────────────────────────────────────

app.registerExtension({
    name: "BAT.VideoLoader",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        // A run that loaded something other than what was asked (start_frame
        // past the end gives the last frame only) says so, naming the node.
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted ? onExecuted.apply(this, arguments) : undefined;
            const w = message?.bat_warning;
            const text = Array.isArray(w) ? w.join(" ") : w;
            if (text) {
                try {
                    app.extensionManager?.toast?.add?.({
                        severity: "warn",
                        // The node's own title only when the artist renamed it:
                        // a fresh node's title IS "🦇 Video Loader".
                        summary: (this.title && !/Video Loader$/.test(this.title))
                            ? `🦇 Video Loader · ${this.title}` : "🦇 Video Loader",
                        detail: text, life: 8000,
                    });
                } catch (_) { /* no toast service: the console line below stays */ }
                console.warn(`[Bat_VideoLoader #${this.id}] ${text}`);
            }
            return r;
        };

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            if (!this.widgets) return r;

            // Find the declared widgets.
            const pathIdx = this.widgets.findIndex(w => w.name === "path");
            const startInt = this.widgets.find(w => w.name === "start_frame");
            const endInt = this.widgets.find(w => w.name === "end_frame");

            // Replace path widget with autocompleting one.
            if (pathIdx >= 0) {
                const orig = this.widgets[pathIdx];
                const config = nodeData.input?.required?.path;
                const opts = (config && config[1]) || {};
                const path = makeBatPathWidget({
                    name: "path", value: orig.value || "", options: opts,
                    route: PATH_ROUTE, title: "Video Path",
                });
                path.callback = () => fetchVideoInfo(this);
                installBatPathWidget(this, pathIdx, path);
            }

            // Keep the INT widgets visible so the user can type exact
            // start/end frame numbers. The trim widget reads them via
            // getters on every draw, so two-way sync is automatic.
            // Just attach callbacks that enforce start <= end and trigger
            // a thumbnail refresh when the user edits them directly.
            this._batStartInt = startInt;
            this._batEndInt = endInt;

            const self = this;
            const refreshAfterTyped = (which) => {
                // end_frame -1 is the backend's "to the last frame". It used
                // to be clamped up to 0 (a one-frame load), and while it was
                // -1 any typed start collapsed both to 0. Show it as the last
                // frame when the clip is known, as loading does; keep -1 and
                // skip the ordering while it isn't.
                const fc = self.widgets?.find(w => w.type === "BAT.TRIM")?._trim?.frameCount || 0;
                if (endInt && endInt.value < 0) endInt.value = fc > 0 ? fc - 1 : -1;
                const openEnd = !!endInt && endInt.value < 0;
                if (startInt && endInt && !openEnd && startInt.value > endInt.value) {
                    if (which === "start") startInt.value = endInt.value;
                    else                   endInt.value   = startInt.value;
                }
                if (startInt && startInt.value < 0) startInt.value = 0;
                redrawTrim(self, self.widgets?.find(w => w.name === "trim"));
                syncPreviewRange(self);
                debouncedFetchStart(self);
                debouncedFetchEnd(self);
            };
            if (startInt) {
                const orig = startInt.callback;
                startInt.callback = function (v) {
                    if (orig) orig.apply(this, arguments);
                    refreshAfterTyped("start");
                };
            }
            if (endInt) {
                const orig = endInt.callback;
                endInt.callback = function (v) {
                    if (orig) orig.apply(this, arguments);
                    refreshAfterTyped("end");
                };
            }

            // Append the trim widget after the INT widgets so the
            // text inputs appear above the scrubber.
            if (startInt && endInt) {
                this.widgets.push(makeTrimWidget(this, startInt, endInt));
                // Both AFTER insertion, on the widget the list actually holds:
                // adoption on insertion would undo either done beforehand (see
                // bindTrimAccessors). unpin: the trim widget hit-tests against
                // the width it was last drawn at, so a stamped widget.width
                // puts every handle and step button beside where it appears.
                const trim = this.widgets.find(w => w.name === "trim");
                if (trim) unpinWidgetWidth(bindTrimAccessors(trim, startInt, endInt));
            }

            // Attach the HTML5 video preview underneath. addDOMWidget
            // positions a DOM element over the canvas wherever this node
            // is, and ComfyUI clips/scrolls it for us. serialize:false so
            // it isn't persisted in the workflow JSON.
            const preview = makePreviewWidget();
            this._batPreview = preview;
            // Release the <video> (preload="auto" keeps buffering the file),
            // any info lookup still in flight, and the trim widget's Nodes 2.0
            // hover listeners when the node is deleted.
            const node = this;
            batTrack(this).dispose(() => {
                preview.dispose();
                if (node._batInfoAbort) { try { node._batInfoAbort.abort(); } catch (_) {} }
                node.widgets?.find(w => w.name === "trim")?._unbindHover?.();
            });
            // Dual-mode sizing. The preview pane's own height is declared here
            // (PREVIEW_H) so Nodes 2.0 can size the node from the widget rather
            // than from the `computeSize() + previewH` arithmetic below, which
            // is Nodes-1.0-only semantics.
            addBatDOMWidget(this, "video_preview", "video_preview", preview.element, {
                minWidth: 420, height: VIDEO_PANE_H, growable: true,
            });

            // For freshly-added nodes only; on workflow restore, the
            // saved widget values aren't applied until after onConfigure,
            // so the info-fetch there gets the right start/end.
            queueMicrotask(() => fetchVideoInfo(this));

            // Resize node to fit. Bump min width so the IN/OUT step button
            // clusters + status line don't crowd each other, and add room for
            // the preview pane below the trim widget. Under 2.0 the height
            // comes from each widget's computeLayoutSize, so only the width
            // floor applies — without it a fresh node opened at the default
            // ~250px, too narrow for the trim controls.
            if (!vueNodesEnabled()) {
                // computeSize() already counts the preview widget (its min
                // height is VIDEO_PANE_H); adding it again opened every new
                // node with a pane's worth of empty black below the player.
                const computed = this.computeSize();
                this.size = [
                    Math.max(420, this.size[0] || 0, computed[0]),
                    computed[1],
                ];
                this.setDirtyCanvas?.(true, true);
            } else {
                clampNodeSize(this, 420, 0);
            }
            return r;
        };

        // Fires after ComfyUI restores widget values from the saved
        // workflow. Re-fetch info so the trim widget reflects the
        // persisted start_frame / end_frame.
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            queueMicrotask(() => fetchVideoInfo(this));
            return r;
        };

        // Hover under Nodes 1.0. LGraphCanvas forwards pointermove to
        // widget.mouse() only while a press is in progress (node_widget is set
        // by processWidgetClick), so a plain hover never reached the trim
        // widget and the hairline and I / O keys were dead here too. The node
        // does get every hover move, in node-local graph units — the space the
        // widget was drawn in at (_last_w, _last_y). Under 2.0 the widget's own
        // canvas listener covers it (_bindHoverCanvas), so this stays out.
        const trimHover = (node, lx, ly) => {
            if (globalThis.LiteGraph?.vueNodesMode) return;
            const trim = node.widgets?.find(w => w.type === "BAT.TRIM");
            if (!trim || trim._last_y == null || trim._trim.dragMode != null) return;
            const L = trim._layout(trim._last_w || node.size[0], trim._last_y);
            // Off the timeline rows _hoverAt clears it; redraw only on a change.
            if (trim._hoverAt(lx, ly, L)) redrawTrim(node, trim);
        };
        const onMouseMove = nodeType.prototype.onMouseMove;
        nodeType.prototype.onMouseMove = function (e, pos) {
            const r = onMouseMove ? onMouseMove.apply(this, arguments) : undefined;
            if (pos) trimHover(this, pos[0], pos[1]);
            return r;
        };
        const onMouseLeave = nodeType.prototype.onMouseLeave;
        nodeType.prototype.onMouseLeave = function () {
            const r = onMouseLeave ? onMouseLeave.apply(this, arguments) : undefined;
            trimHover(this, -1, -1e9);
            return r;
        };
    },
});
