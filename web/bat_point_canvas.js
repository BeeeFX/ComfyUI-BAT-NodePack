/**
 * 🦇 Point canvas: positive / negative points and one box over a picture.
 *
 * The editor behind 🦇 Points Editor (and, from the next step, the 🦇 SeC
 * Segmenter's prompt editor). Behaviour spec: docs/points-editor-spec.md.
 * Written for this pack on BAT's own helpers; it replaces a fork of KJNodes'
 * editor (GPL-3.0), and none of that code is used here.
 *
 * Model: everything is in PLATE pixels (the node's width × height). The
 * canvas only maps that space onto the screen (fit, then the shared
 * display-only zoom / pan). The state is read from and written back to the
 * node's hidden widgets in the formats saved workflows already hold:
 *   points_store     {"positive": [{x, y}], "negative": [{x, y}]}
 *   coordinates      [{x, y}]           (positive)
 *   neg_coordinates  [{x, y}]           (negative)
 *   bbox_store       [{startX, startY, endX, endY}]   or [{}]
 *   bboxes           the same
 *
 * The pure helpers at the top have no DOM, so tests run them under quickjs.
 */

import { attachZoomControl } from "./bat_zoom_control.js";
import { markBatWidget } from "./bat_paste_guard.js";

// ── pure helpers (tested in tests/verify_points_editor_js.py) ──────────────

/** A widget's JSON, or `fallback` for "", bad text or the wrong shape. */
export function parseJson(raw, fallback) {
    if (raw == null || raw === "") return fallback;
    try { return JSON.parse(raw); } catch (_) { return fallback; }
}

function pointList(v) {
    if (!Array.isArray(v)) return [];
    const out = [];
    for (const p of v) {
        const x = Number(p?.x), y = Number(p?.y);
        if (Number.isFinite(x) && Number.isFinite(y)) out.push({ x, y });
    }
    return out;
}

/** The single box in a saved `[{startX, startY, endX, endY}]`, or null. */
export function boxFromList(v) {
    const b = Array.isArray(v) ? v[0] : null;
    const k = ["startX", "startY", "endX", "endY"];
    if (!b || !k.every((n) => Number.isFinite(Number(b[n])))) return null;
    return { x1: Number(b.startX), y1: Number(b.startY), x2: Number(b.endX), y2: Number(b.endY) };
}

/** The editor state a node's widgets hold. points_store wins when it has
 *  anything; older saves only filled coordinates / neg_coordinates. */
export function readState(values) {
    const store = parseJson(values.points_store, null);
    let pos = pointList(store?.positive), neg = pointList(store?.negative);
    if (!pos.length && !neg.length) {
        pos = pointList(parseJson(values.coordinates, []));
        neg = pointList(parseJson(values.neg_coordinates, []));
    }
    const box = boxFromList(parseJson(values.bbox_store, null))
        || boxFromList(parseJson(values.bboxes, null));
    return { pos, neg, box };
}

const r2 = (v) => Math.round(v * 100) / 100;

/** The widget values for an editor state (the saved formats, see top). */
export function writeState(state) {
    const pts = (l) => l.map((p) => ({ x: r2(p.x), y: r2(p.y) }));
    const box = state.box
        ? [{ startX: r2(state.box.x1), startY: r2(state.box.y1), endX: r2(state.box.x2), endY: r2(state.box.y2) }]
        : [{}];
    const boxJson = JSON.stringify(box);
    return {
        points_store: JSON.stringify({ positive: pts(state.pos), negative: pts(state.neg) }),
        coordinates: JSON.stringify(pts(state.pos)),
        neg_coordinates: JSON.stringify(pts(state.neg)),
        bbox_store: boxJson,
        bboxes: boxJson,
    };
}

/** A box with x1 <= x2 and y1 <= y2, whichever corner it was drawn from. */
export function normBox(b) {
    return { x1: Math.min(b.x1, b.x2), y1: Math.min(b.y1, b.y2),
             x2: Math.max(b.x1, b.x2), y2: Math.max(b.y1, b.y2) };
}

/** What a press at (x, y) grabs on `box`, `tol` (plate px) around its edges:
 *  "nw" … "se" for a corner, "n"/"s"/"e"/"w" for an edge, "move" inside. */
export function boxHit(box, x, y, tol) {
    if (!box) return null;
    const b = normBox(box);
    if (x < b.x1 - tol || x > b.x2 + tol || y < b.y1 - tol || y > b.y2 + tol) return null;
    const n = Math.abs(y - b.y1) <= tol, s = Math.abs(y - b.y2) <= tol;
    const w = Math.abs(x - b.x1) <= tol, e = Math.abs(x - b.x2) <= tol;
    const v = n ? "n" : s ? "s" : "", h = w ? "w" : e ? "e" : "";
    if (v || h) return v + h;
    return "move";
}

/** The CSS cursor for a boxHit result. */
export function boxCursor(hit) {
    return { n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize",
             nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize",
             move: "move" }[hit] || "";
}

/** The box after dragging grab `hit` by (dx, dy) from `start`, kept on the
 *  W×H plate. A move slides the whole box; a corner / edge moves its sides. */
export function dragBox(start, hit, dx, dy, W, H) {
    const b = normBox(start);
    if (hit === "move") {
        const w = b.x2 - b.x1, h = b.y2 - b.y1;
        const x1 = Math.min(Math.max(0, b.x1 + dx), Math.max(0, W - w));
        const y1 = Math.min(Math.max(0, b.y1 + dy), Math.max(0, H - h));
        return { x1, y1, x2: x1 + w, y2: y1 + h };
    }
    const c = (v, hi) => Math.min(Math.max(0, v), hi);
    const out = { ...b };
    if (hit.includes("w")) out.x1 = c(b.x1 + dx, W);
    if (hit.includes("e")) out.x2 = c(b.x2 + dx, W);
    if (hit.includes("n")) out.y1 = c(b.y1 + dy, H);
    if (hit.includes("s")) out.y2 = c(b.y2 + dy, H);
    return normBox(out);
}

/** Index of the point within `tol` of (x, y), nearest first; -1 if none. */
export function pointAt(list, x, y, tol) {
    let best = -1, bestD = tol * tol;
    list.forEach((p, i) => {
        const d = (p.x - x) ** 2 + (p.y - y) ** 2;
        if (d <= bestD) { best = i; bestD = d; }
    });
    return best;
}

/** Display mapping: the W×H plate fitted to a cw×ch canvas, then the
 *  display-only zoom and pan. Returns {scale, ox, oy}. */
export function fitTransform(cw, ch, W, H, zoom = 1, panX = 0, panY = 0) {
    const fit = Math.min(cw / Math.max(1, W), ch / Math.max(1, H));
    const scale = fit * (zoom || 1);
    return { scale, ox: (cw - W * scale) / 2 + panX, oy: (ch - H * scale) / 2 + panY };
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

// ── the editor ─────────────────────────────────────────────────────────────

const POINT_R = 6;              // handle radius, display px, at handle scale 1
const SCALE_KEY = "bat-pe-handle-scale";
const COLORS = { pos: "#3fd36b", neg: "#ff5a5a", box: "#4aa3ff" };

/**
 * One editor on one node. `opts`:
 *   track       batTrack(node), for listeners / observers / teardown
 *   widgets     { name: widget } for the five state widgets + width / height
 *   emptyHint   [title, line] shown with no picture
 *   onChange()  after every edit (the node marks itself dirty)
 */
export class PointCanvas {
    constructor(opts) {
        this.opts = opts;
        this.w = opts.widgets;
        this.img = null;
        this.drag = null;
        this.hover = null;
        this.sel = null;                       // {kind: "pos"|"neg", i}
        this.view = { dispZoom: 1, panX: 0, panY: 0 };
        let hs = 1;
        try { hs = parseFloat(localStorage.getItem(SCALE_KEY)) || 1; } catch (_) {}
        this.handleScale = Math.min(3, Math.max(0.3, hs));
        this.state = { pos: [], neg: [], box: null };
        this._build();
        this.load();
    }

    // plate size: the width / height widgets
    get W() { return Math.max(1, Number(this.w.width?.value) || 512); }
    get H() { return Math.max(1, Number(this.w.height?.value) || 512); }

    /** Re-read the state from the widgets (a load, an undo). */
    load() {
        const v = {};
        for (const k of ["points_store", "coordinates", "neg_coordinates", "bbox_store", "bboxes"]) {
            v[k] = this.w[k]?.value;
        }
        this.state = readState(v);
        this.render();
    }

    /** Write the state to the widgets. */
    save() {
        const out = writeState(this.state);
        for (const [k, val] of Object.entries(out)) if (this.w[k]) this.w[k].value = val;
        this.opts.onChange?.();
    }

    /** Show `src` (a data / blob URL). `trueW/H` are the plate's real size
     *  when the picture is a downscaled preview of it. */
    setPicture(src, trueW, trueH, opts = {}) {
        const img = new Image();
        img.onload = () => this.showPicture(img, trueW, trueH, opts);
        img.src = src;
    }

    /** Show an already-loaded image or canvas element (a strip frame, a
     *  captured video frame). With `resize`, the plate size becomes trueW/H,
     *  or the element's own size. */
    showPicture(el, trueW, trueH, { resize = true } = {}) {
        this.img = el;
        if (resize) {
            const W = trueW || el.naturalWidth || el.width, H = trueH || el.naturalHeight || el.height;
            const before = [this.W, this.H];
            if (this.w.width && W) this.w.width.value = W;
            if (this.w.height && H) this.w.height.value = H;
            if (before[0] !== this.W || before[1] !== this.H) this.opts.onPlateResized?.(...before);
        }
        this.render();
    }

    clearPicture() { this.img = null; this.render(); }

    // ── DOM ──
    _build() {
        const root = document.createElement("div");
        root.className = "bat-pc-root";
        root.style.cssText = "position:relative;width:100%;height:100%;min-height:120px;"
            + "background:#111;border-radius:4px;overflow:hidden;";
        markBatWidget(root);
        const canvas = document.createElement("canvas");
        canvas.style.cssText = "width:100%;height:100%;display:block;touch-action:none;";
        root.appendChild(canvas);
        this.root = root; this.canvas = canvas; this.ctx = canvas.getContext("2d");

        // Handle size: display only, remembered per browser.
        const wrap = document.createElement("div");
        wrap.className = "bat-pc-handles";
        wrap.title = "Size of the point handles (display only)";
        // Top left: the fullscreen button owns the top right corner.
        wrap.style.cssText = "position:absolute;top:6px;left:8px;display:flex;align-items:center;"
            + "gap:6px;font:11px monospace;color:#cdd;background:rgba(0,0,0,.55);padding:3px 8px;"
            + "border-radius:4px;";
        const slider = document.createElement("input");
        slider.type = "range"; slider.min = "30"; slider.max = "300"; slider.step = "5";
        slider.value = String(Math.round(this.handleScale * 100));
        slider.style.width = "90px";
        slider.addEventListener("pointerdown", (e) => e.stopPropagation());
        slider.addEventListener("input", () => {
            this.handleScale = Math.min(3, Math.max(0.3, parseInt(slider.value, 10) / 100));
            try { localStorage.setItem(SCALE_KEY, String(this.handleScale)); } catch (_) {}
            this.render();
        });
        wrap.append(document.createTextNode("handles"), slider);
        root.appendChild(wrap);

        const t = this.opts.track;
        t.observer(new ResizeObserver(() => this.render()), root);
        attachZoomControl({ wrap: root, canvas, state: this.view, onChange: () => this.render(),
                            corner: "bl", scope: root });
        t.listener(canvas, "pointerdown", (e) => this._down(e));
        t.listener(canvas, "pointermove", (e) => this._move(e));
        t.listener(canvas, "pointerup", (e) => this._up(e));
        t.listener(canvas, "pointercancel", (e) => this._up(e));
        t.listener(canvas, "contextmenu", (e) => e.preventDefault());
        t.listener(root, "dragover", (e) => {
            if ([...(e.dataTransfer?.items || [])].some((i) => i.type?.startsWith("image/"))) {
                e.preventDefault(); e.stopPropagation();
            }
        });
        t.listener(root, "drop", (e) => {
            const f = [...(e.dataTransfer?.files || [])].find((x) => x.type?.startsWith("image/"));
            if (!f) return;
            e.preventDefault(); e.stopPropagation();
            this.opts.onFile?.(f);
        });
        t.dispose(() => this._closeMenu());
    }

    // ── mapping ──
    _xf() {
        const cw = this.canvas.clientWidth || 1, ch = this.canvas.clientHeight || 1;
        return fitTransform(cw, ch, this.W, this.H, this.view.dispZoom, this.view.panX, this.view.panY);
    }
    _toPlate(e) {
        const r = this.canvas.getBoundingClientRect();
        const sx = this.canvas.clientWidth / (r.width || 1), sy = this.canvas.clientHeight / (r.height || 1);
        const { scale, ox, oy } = this._xf();
        return { x: ((e.clientX - r.left) * sx - ox) / scale, y: ((e.clientY - r.top) * sy - oy) / scale };
    }
    _clamp(p) { return { x: Math.min(Math.max(0, p.x), this.W), y: Math.min(Math.max(0, p.y), this.H) }; }
    _tol() { return (POINT_R * this.handleScale + 3) / this._xf().scale; }

    // ── pointer ──
    _down(e) {
        if (e.button === 1) return;                        // middle: the zoom control pans
        const p = this._toPlate(e), c = this._clamp(p), tol = this._tol();
        const s = this.state;
        const grab = (kind, i) => {
            this.drag = { kind, i };
            this.sel = { kind, i };
            try { this.canvas.setPointerCapture(e.pointerId); } catch (_) {}
        };
        if (e.shiftKey && (e.button === 0 || e.button === 2)) {
            const kind = e.button === 0 ? "pos" : "neg";
            s[kind].push(c);
            grab(kind, s[kind].length - 1);
            this.save(); this.render(); e.preventDefault(); return;
        }
        if (e.button === 2) {
            e.preventDefault();
            let i = pointAt(s.pos, p.x, p.y, tol);
            if (i >= 0) { s.pos.splice(i, 1); this.sel = null; this.save(); this.render(); return; }
            i = pointAt(s.neg, p.x, p.y, tol);
            if (i >= 0) { s.neg.splice(i, 1); this.sel = null; this.save(); this.render(); return; }
            if (boxHit(s.box, p.x, p.y, tol)) { s.box = null; this.save(); this.render(); return; }
            this._openMenu(e);
            return;
        }
        if (e.button !== 0) return;
        if (e.ctrlKey || e.metaKey) {
            s.box = { x1: c.x, y1: c.y, x2: c.x, y2: c.y };
            this.drag = { kind: "draw", anchor: c };
            try { this.canvas.setPointerCapture(e.pointerId); } catch (_) {}
            this.render(); e.preventDefault(); return;
        }
        // Points before the box: a point on the box's edge stays reachable.
        let i = pointAt(s.pos, p.x, p.y, tol);
        if (i >= 0) { grab("pos", i); this.render(); e.preventDefault(); return; }
        i = pointAt(s.neg, p.x, p.y, tol);
        if (i >= 0) { grab("neg", i); this.render(); e.preventDefault(); return; }
        const hit = boxHit(s.box, p.x, p.y, tol);
        if (hit) {
            this.drag = { kind: "box", hit, start: { ...s.box }, from: p };
            try { this.canvas.setPointerCapture(e.pointerId); } catch (_) {}
            e.preventDefault();
        }
    }

    _move(e) {
        const p = this._toPlate(e), d = this.drag, s = this.state;
        if (!d) {
            const tol = this._tol();
            const overPoint = pointAt(s.pos, p.x, p.y, tol) >= 0 || pointAt(s.neg, p.x, p.y, tol) >= 0;
            this.canvas.style.cursor = overPoint ? "grab" : boxCursor(boxHit(s.box, p.x, p.y, tol));
            return;
        }
        const c = this._clamp(p);
        if (d.kind === "pos" || d.kind === "neg") s[d.kind][d.i] = c;
        else if (d.kind === "draw") s.box = { x1: d.anchor.x, y1: d.anchor.y, x2: c.x, y2: c.y };
        else if (d.kind === "box") s.box = dragBox(d.start, d.hit, p.x - d.from.x, p.y - d.from.y, this.W, this.H);
        this.render();
    }

    _up(e) {
        const d = this.drag;
        if (!d) return;
        this.drag = null;
        try { this.canvas.releasePointerCapture(e.pointerId); } catch (_) {}
        if (d.kind === "draw" && this.state.box) {
            const b = normBox(this.state.box);
            // A click without a drag draws nothing.
            this.state.box = (b.x2 - b.x1 >= 1 && b.y2 - b.y1 >= 1) ? b : null;
        } else if (d.kind === "box" && this.state.box) {
            this.state.box = normBox(this.state.box);
        }
        this.save(); this.render();
    }

    // ── context menu ──
    _openMenu(e) {
        this._closeMenu();
        const m = document.createElement("div");
        m.className = "bat-pc-menu";
        m.style.cssText = `position:fixed;left:${e.clientX}px;top:${e.clientY}px;z-index:10000;`
            + "background:#222;border:1px solid #444;border-radius:4px;padding:3px 0;"
            + "font:12px sans-serif;color:#ddd;min-width:130px;box-shadow:0 4px 12px rgba(0,0,0,.5);";
        const items = this.opts.menu || [["Load Image…", () => this.opts.onLoadImage?.()],
                                         ["Clear Image", () => this.opts.onClearImage?.()]];
        for (const [label, fn] of items) {
            const it = document.createElement("div");
            it.textContent = label;
            it.style.cssText = "padding:4px 12px;cursor:pointer;";
            it.addEventListener("pointerenter", () => { it.style.background = "#335"; });
            it.addEventListener("pointerleave", () => { it.style.background = ""; });
            it.addEventListener("pointerdown", (ev) => { ev.stopPropagation(); this._closeMenu(); fn(); });
            m.appendChild(it);
        }
        document.body.appendChild(m);
        this._menu = m;
        // Any other press closes it; registered on the next tick so this one doesn't.
        this._menuAway = (ev) => { if (!m.contains(ev.target)) this._closeMenu(); };
        setTimeout(() => { if (this._menu === m) document.addEventListener("pointerdown", this._menuAway, true); }, 0);
    }
    _closeMenu() {
        if (this._menuAway) document.removeEventListener("pointerdown", this._menuAway, true);
        this._menuAway = null;
        this._menu?.remove();
        this._menu = null;
    }

    // ── drawing ──
    render() {
        const cv = this.canvas, ctx = this.ctx;
        if (!cv || !ctx) return;
        const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 2));
        const cw = Math.max(1, cv.clientWidth || 1), ch = Math.max(1, cv.clientHeight || 1);
        if (cv.width !== Math.floor(cw * dpr) || cv.height !== Math.floor(ch * dpr)) {
            cv.width = Math.floor(cw * dpr); cv.height = Math.floor(ch * dpr);
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#111"; ctx.fillRect(0, 0, cw, ch);
        const { scale, ox, oy } = this._xf();
        const W = this.W, H = this.H;
        const X = (x) => ox + x * scale, Y = (y) => oy + y * scale;

        if (this.img) {
            ctx.imageSmoothingEnabled = scale < 1;
            ctx.drawImage(this.img, X(0), Y(0), W * scale, H * scale);
        } else {
            // The plate's outline, so points have a frame before any picture.
            ctx.fillStyle = "#222"; ctx.fillRect(X(0), Y(0), W * scale, H * scale);
            ctx.strokeStyle = "#4a4a4a"; ctx.strokeRect(X(0) + 0.5, Y(0) + 0.5, W * scale - 1, H * scale - 1);
            const [title, line] = this.opts.emptyHint || ["No picture yet",
                "Run once with bg_image wired, or paste / drop an image"];
            // Near the top of the plate: a fresh node's point sits in the middle.
            const ty = Math.max(Y(0), 0) + 40;
            ctx.fillStyle = "#9a9a9a"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
            ctx.font = "13px sans-serif"; ctx.fillText(title, cw / 2, ty);
            ctx.font = "11px sans-serif"; ctx.fillStyle = "#7a7a7a"; ctx.fillText(line, cw / 2, ty + 18);
        }

        const s = this.state;
        if (s.box) {
            const b = normBox(s.box);
            ctx.strokeStyle = COLORS.box; ctx.lineWidth = 2;
            ctx.strokeRect(X(b.x1), Y(b.y1), (b.x2 - b.x1) * scale, (b.y2 - b.y1) * scale);
            ctx.fillStyle = COLORS.box;
            const hs = 3 * this.handleScale + 1;
            for (const [x, y] of [[b.x1, b.y1], [b.x2, b.y1], [b.x1, b.y2], [b.x2, b.y2]]) {
                ctx.fillRect(X(x) - hs, Y(y) - hs, hs * 2, hs * 2);
            }
        }
        const r = POINT_R * this.handleScale;
        const drawPts = (list, kind) => list.forEach((p, i) => {
            const x = X(p.x), y = Y(p.y);
            const selected = this.sel && this.sel.kind === kind && this.sel.i === i;
            ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(0,0,0,.35)"; ctx.fill();
            ctx.lineWidth = selected ? 3 : 2;
            ctx.strokeStyle = selected ? "#fff" : COLORS[kind]; ctx.stroke();
            ctx.beginPath(); ctx.arc(x, y, 1.5, 0, Math.PI * 2);
            ctx.fillStyle = COLORS[kind]; ctx.fill();
            // Index badge, up and right of the handle.
            const label = String(i), br = label.length > 1 ? 8 : 7;
            const bx = x + r * 0.9 + br * 0.4, by = y - r * 0.9 - br * 0.4;
            ctx.beginPath(); ctx.arc(bx, by, br, 0, Math.PI * 2);
            ctx.fillStyle = COLORS[kind]; ctx.fill();
            ctx.fillStyle = "#000"; ctx.font = "bold 10px sans-serif";
            ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(label, bx, by + 0.5);
        });
        drawPts(s.neg, "neg");
        drawPts(s.pos, "pos");
    }
}
