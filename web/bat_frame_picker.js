/**
 * BAT — Bat_FramePicker front-end.
 *
 * Replaces the `path` STRING widget with a rounded path-autocomplete textbox
 * (the same popup the Volt/BAT loaders use, backed by
 * /bat/frame-picker/getpath) and adds a scrollable contact-sheet grid of every
 * frame in the chosen video or sequence. Clicking a cell sets `frame_index`;
 * the node then decodes only that one frame on execute.
 *
 * The grid is virtual: only the rows in view (plus a couple either side) exist
 * as cells, so a 20k-frame sequence costs the same DOM as a 20-frame one, and
 * thumbnails are requested once scrolling pauses rather than for every row
 * flown past. Cells are labelled with the file's own frame number (1001...).
 */

import { app } from "../../scripts/app.js";
import { addBatDOMWidget, clampNodeSize } from "./bat_node_layout.js";
import { installBatPathWidget, makeBatPathWidget } from "./bat_path_widget.js";
import { batTrack } from "./bat_lifecycle.js";
import { api } from "../../scripts/api.js";

const NODE_TYPE = "Bat_FramePicker";
const PATH_ROUTE = "/bat/frame-picker/getpath";
const INFO_ROUTE = "/bat/frame-picker/info";
const FRAME_ROUTE = "/bat/frame-picker/frame";

function debounce(fn, ms) {
    let t = null;
    return (...a) => { if (t) clearTimeout(t); t = setTimeout(() => { t = null; fn(...a); }, ms); };
}

// ─── Contact-sheet grid ───────────────────────────────────────────────────────

const GAP = 6, PAD = 8, BUFFER_ROWS = 2, THUMB_DELAY_MS = 90;

/**
 * The virtual grid's layout and the frames it shows: pure, so the tests run it.
 * Cells are 4:3, at least `cellMin` wide, filling the width like the old CSS
 * `repeat(auto-fill, minmax(cellMin, 1fr))`. `first`/`last` are the frames to
 * build: the rows in view plus BUFFER_ROWS either side.
 */
export function gridWindow({ width, cellMin, frames, scrollTop, viewH }) {
    const inner = Math.max(1, width - 2 * PAD);
    const cols = Math.max(1, Math.floor((inner + GAP) / (cellMin + GAP)));
    const cellW = (inner - GAP * (cols - 1)) / cols;
    const cellH = cellW * 0.75;
    const rowH = cellH + GAP;
    const rows = Math.ceil(frames / cols);
    const total = rows ? 2 * PAD + rows * rowH - GAP : 0;
    if (!rows) return { cols, cellW, cellH, rowH, rows, total, first: 0, last: -1 };
    const r0 = Math.max(0, Math.floor((scrollTop - PAD) / rowH) - BUFFER_ROWS);
    const r1 = Math.min(rows - 1, Math.ceil((scrollTop + viewH - PAD) / rowH) + BUFFER_ROWS);
    return { cols, cellW, cellH, rowH, rows, total,
             first: r0 * cols, last: Math.min(frames - 1, (r1 + 1) * cols - 1) };
}

/** The number a frame is known by: the file's own for a sequence, else its index. */
export function frameLabel(st, i) {
    return st.numbers ? st.numbers[i] : (st.first || 0) + i;
}

function makeGridWidget() {
    const root = document.createElement("div");
    root.style.cssText = "position:relative;display:flex;flex-direction:column;height:100%;width:100%;box-sizing:border-box;background:#0c0c0c;border:1px solid #2a2a2a;border-radius:4px;overflow:hidden;";

    const bar = document.createElement("div");
    bar.style.cssText = "display:flex;align-items:center;gap:8px;padding:5px 8px;background:#161616;font:11px monospace;color:#bbb;";
    const label = document.createElement("span");
    label.textContent = "no source";
    label.style.cssText = "white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0;";
    const sizeWrap = document.createElement("label");
    sizeWrap.style.cssText = "display:flex;align-items:center;gap:6px;margin-left:auto;";
    const slider = document.createElement("input");
    slider.type = "range"; slider.min = "48"; slider.max = "200";
    slider.title = "Thumbnail size";
    let cell = null;
    try { cell = localStorage.getItem("bat-frame-cell"); } catch (_) { /* storage disabled */ }
    slider.value = cell || "96";
    sizeWrap.append(document.createTextNode("size"), slider);
    bar.append(label, sizeWrap);

    // Cells are absolutely placed over a spacer as tall as the whole sheet.
    const grid = document.createElement("div");
    grid.style.cssText = "flex:1;overflow-y:auto;position:relative;min-height:0;";
    const spacer = document.createElement("div");
    spacer.style.cssText = "position:absolute;left:0;top:0;width:1px;height:0;pointer-events:none;";
    grid.appendChild(spacer);

    // Centred over the empty grid, like Crop's and SAM 3.1's: a fresh node
    // used to open as a tall black pane with only "no source" in the bar.
    const hint = document.createElement("div");
    hint.style.cssText = "position:absolute;left:0;right:0;top:28px;bottom:0;display:flex;align-items:center;justify-content:center;text-align:center;padding:0 20px;font:12px sans-serif;color:#9aa;pointer-events:none;";

    root.append(bar, grid, hint);
    return { element: root, grid, spacer, slider, label, hint };
}

const HINT_NO_PATH = "Enter a video or a #### frame sequence in path to see its frames";

/** Show `text` over the grid while it has no frames. */
function setHint(preview, text, hasFrames = false) {
    preview.hint.textContent = text;
    preview.hint.style.display = hasFrames ? "none" : "flex";
}

function clearCells(st) {
    for (const el of st.cells.values()) {
        el.querySelector("img")?.removeAttribute("src");    // cancels a pending fetch
        el.remove();
    }
    st.cells.clear();
}

async function fetchInfo(node) {
    const st = node._batFrame;
    if (!st) return;
    const path = st.pathW.value;
    if (!path) { st.frames = 0; buildGrid(node); st.preview.label.textContent = "no source"; setHint(st.preview, HINT_NO_PATH); return; }

    // Sequence guard + abort. Counting a large sequence on NFS can take seconds,
    // so two overlapping lookups could resolve out of order and leave the grid
    // showing the frame count of a path the artist already navigated away from.
    // Only the newest request is allowed to touch the UI; older ones are
    // aborted and their late responses ignored.
    const seq = ++st._seq;
    if (st._abort) { try { st._abort.abort(); } catch (_) {} }
    const ac = (typeof AbortController === "function") ? new AbortController() : null;
    st._abort = ac;

    try {
        const r = await fetch(
            api.apiURL(`${INFO_ROUTE}?path=${encodeURIComponent(path)}`),
            ac ? { signal: ac.signal } : undefined,
        );
        const info = await r.json();
        if (seq !== st._seq) return;                 // superseded — drop it
        if (!info.ok) { st.frames = 0; buildGrid(node); st.preview.label.textContent = info.error || "could not read source"; setHint(st.preview, "No frames to show for this path"); return; }
        st.frames = info.frames || 0;
        st.type = info.type || "";
        st.first = Number.isFinite(info.first) ? info.first : 0;
        st.numbers = Array.isArray(info.numbers) && info.numbers.length === st.frames ? info.numbers : null;
        st.missing = info.missing | 0;
        buildGrid(node);
        node.setDirtyCanvas(true, true);
    } catch (e) {
        if (e && e.name === "AbortError") return;    // expected on supersede
        if (seq !== st._seq) return;
        st.preview.label.textContent = "lookup failed";
        if (!st.frames) setHint(st.preview, "No frames to show for this path");
    } finally {
        if (st._abort === ac) st._abort = null;
    }
}

function buildGrid(node) {
    const st = node._batFrame;
    clearCells(st);
    st.preview.grid.scrollTop = 0;
    const frames = st.frames || 0;
    let text = `${frames} frames · ${st.type || "—"}`;
    if (frames && st.type === "sequence") {
        text += ` · ${frameLabel(st, 0)}–${frameLabel(st, frames - 1)}`;
        if (st.missing) text += ` · ${st.missing} missing`;
    }
    st.preview.label.textContent = text;
    st.preview.label.title = text;
    setHint(st.preview, "No frames found", frames > 0);
    renderGrid(node);
}

function makeCell(node, i) {
    const st = node._batFrame;
    const cell = document.createElement("div");
    cell.dataset.frame = String(i);
    cell.style.cssText = "position:absolute;background:#1a1a1a;border:2px solid transparent;border-radius:3px;overflow:hidden;cursor:pointer;box-sizing:border-box;";
    const img = document.createElement("img");
    img.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:block;";
    img.draggable = false;
    const num = document.createElement("span");
    const n = frameLabel(st, i);
    num.textContent = n;
    num.style.cssText = "position:absolute;left:3px;bottom:3px;font:10px monospace;color:#fff;background:rgba(0,0,0,0.6);padding:0 3px;border-radius:2px;";
    cell.title = n === i ? `frame ${i}` : `frame ${n} (frame_index ${i})`;
    cell.append(img, num);
    cell.onclick = () => selectFrame(node, i);
    return cell;
}

/** Build the cells in view, drop the rest, and place them. Cheap: called on scroll. */
function renderGrid(node) {
    const st = node._batFrame;
    const g = st.preview.grid;
    const frames = st.frames || 0;
    const win = gridWindow({ width: g.clientWidth, cellMin: Number(st.preview.slider.value) || 96,
                             frames, scrollTop: g.scrollTop, viewH: g.clientHeight });
    st.win = win;
    st.preview.spacer.style.height = `${win.total}px`;
    for (const [f, el] of st.cells) {
        if (f < win.first || f > win.last) {
            el.querySelector("img")?.removeAttribute("src");
            el.remove();
            st.cells.delete(f);
        }
    }
    const sel = st.frameW.value | 0;
    for (let f = win.first; f <= win.last; f++) {
        let el = st.cells.get(f);
        if (!el) { el = makeCell(node, f); st.cells.set(f, el); g.appendChild(el); }
        const r = Math.floor(f / win.cols), c = f % win.cols;
        el.style.left = `${PAD + c * (win.cellW + GAP)}px`;
        el.style.top = `${PAD + r * win.rowH}px`;
        el.style.width = `${win.cellW}px`;
        el.style.height = `${win.cellH}px`;
        el.style.borderColor = f === sel ? "#7ec0ee" : "transparent";
    }
    // Thumbnails once the view settles: a fling through thousands of rows
    // used to queue a decode for every cell it passed.
    clearTimeout(st._thumbT);
    st._thumbT = setTimeout(() => {
        const path = st.pathW.value;
        for (const [f, el] of st.cells) {
            const img = el.querySelector("img");
            if (img && !img.getAttribute("src")) {
                img.src = api.apiURL(`${FRAME_ROUTE}?path=${encodeURIComponent(path)}&frame=${f}&max_w=256`);
            }
        }
    }, THUMB_DELAY_MS);
}

function scheduleRender(node) {
    const st = node._batFrame;
    if (!st || st._raf) return;
    st._raf = requestAnimationFrame(() => { st._raf = 0; renderGrid(node); });
}

function selectFrame(node, i) {
    const st = node._batFrame;
    st.frameW.value = i;
    st.frameW.callback?.(i);
    highlightSelected(node);
    node.setDirtyCanvas(true, true);
}

/** Outline the selected cell and scroll its row into view (a typed frame_index). */
function highlightSelected(node) {
    const st = node._batFrame;
    const sel = st.frameW.value | 0;
    const g = st.preview.grid, win = st.win;
    if (win && win.rows && sel < (st.frames || 0)) {
        const top = PAD + Math.floor(sel / win.cols) * win.rowH;
        if (top < g.scrollTop) g.scrollTop = top - PAD;
        else if (top + win.cellH > g.scrollTop + g.clientHeight) g.scrollTop = top + win.cellH - g.clientHeight + PAD;
    }
    renderGrid(node);
}

app.registerExtension({
    name: "BAT.FramePicker",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            if (!this.widgets) return r;

            const pathIdx = this.widgets.findIndex(w => w.name === "path");
            const frameW = this.widgets.find(w => w.name === "frame_index");
            if (pathIdx < 0 || !frameW) return r;

            // Swap the plain path STRING widget for the autocompleting one.
            const orig = this.widgets[pathIdx];
            const config = nodeData.input?.required?.path;
            const opts = (config && config[1]) || {};
            const pathW = installBatPathWidget(this, pathIdx, makeBatPathWidget({
                name: "path", value: orig.value || "", options: opts,
                route: PATH_ROUTE, title: "Frame Source",
            }));

            const preview = makeGridWidget();
            // Dual-mode sizing — the contact-sheet grid is flex:1 inside a
            // height:100% root, so it had no height source under Nodes 2.0.
            // 280: about three rows of thumbnails at the default size; 520
            // opened a ~650 px node that was an empty black pane until a path
            // was set. maxHeight keeps the old ceiling (520 x 3) so a node
            // saved dragged tall still fills with the grid.
            addBatDOMWidget(this, "frame_grid", "frame_grid", preview.element, {
                minWidth: 420, height: 280, growable: true, maxHeight: 1560,
            });

            // `_seq` stamps each fetchInfo() call so a slow response for an old
            // path can't overwrite the grid for the path the artist is on now
            // (a 20k-file sequence on NFS can take seconds to count).
            this._batFrame = { pathW, frameW, preview, frames: 0, type: "",
                               first: 0, numbers: null, missing: 0,
                               cells: new Map(), win: null, _raf: 0, _thumbT: 0,
                               _seq: 0, _abort: null };

            const node = this;
            // Scroll and resize re-place the cells; the size slider keeps the
            // frame at the top of the view where it was.
            preview.grid.addEventListener("scroll", () => scheduleRender(node), { passive: true });
            const ro = typeof ResizeObserver === "function" ? new ResizeObserver(() => scheduleRender(node)) : null;
            ro?.observe(preview.grid);
            preview.slider.addEventListener("input", () => {
                const st = node._batFrame, win = st.win;
                const topFrame = win && win.rows
                    ? Math.max(0, Math.floor((preview.grid.scrollTop - PAD) / win.rowH)) * win.cols : 0;
                try { localStorage.setItem("bat-frame-cell", preview.slider.value); } catch (_) { /* storage disabled */ }
                renderGrid(node);
                const w = st.win;
                if (w && w.rows) preview.grid.scrollTop = Math.floor(topFrame / w.cols) * w.rowH;
                renderGrid(node);
            });
            // Release the observers, timers and cells plus any in-flight
            // request when the node is deleted.
            const track = batTrack(this);
            track.dispose(() => {
                const st = node._batFrame;
                if (!st) return;
                try { ro?.disconnect(); } catch (_) {}
                clearTimeout(st._thumbT);
                if (st._raf) cancelAnimationFrame(st._raf);
                clearCells(st);
                if (st._abort) { try { st._abort.abort(); } catch (_) {} st._abort = null; }
            });
            const refetch = debounce(() => fetchInfo(node), 300);
            pathW.callback = () => refetch();
            const origFrameCb = frameW.callback;
            frameW.callback = function (v) { origFrameCb?.apply(this, arguments); highlightSelected(node); };

            clampNodeSize(this, 420, 280);
            queueMicrotask(() => fetchInfo(this));
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            queueMicrotask(() => fetchInfo(this));
            return r;
        };
    },
});
