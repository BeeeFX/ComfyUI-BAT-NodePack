/**
 * BAT — dual-mode DOM-widget sizing (ComfyUI Nodes 1.0 + Nodes 2.0).
 *
 * The problem
 * -----------
 * Nodes 1.0 (classic litegraph canvas) sizes a node from `node.size`, so the
 * editors set `this.size = [w, h]` right after addDOMWidget and everything
 * lines up.
 *
 * Nodes 2.0 (`Comfy.VueNodes.Enabled`, DOM/Vue rendering) computes node height
 * BOTTOM-UP from each widget's `computeLayoutSize()`, which returns
 * `{ minHeight, maxHeight, minWidth }`. The built-in DOMWidgetImpl reads
 * `options.getMinHeight?.()` / `options.getMaxHeight?.()`, falling back to the
 * CSS custom properties `--comfy-widget-min-height` / `--comfy-widget-max-height`.
 * A direct `node.size = [...]` assignment is simply ignored there (and actively
 * recomputed away when `Comfy.VueNodes.AutoScaleLayout` is on).
 *
 * (Frontend 1.55 correction: the Vue renderer now sizes from the DOM. The widget
 * grid only asks whether `computeLayoutSize` EXISTS — it gets a stretchy `auto`
 * row (WidgetGrid.vue) — and never reads the numbers; the element's own CSS
 * min-height is what holds the editor open. `node.size` is no longer ignored:
 * it is the layout store's stored rect, which the Vue node uses as its WIDTH and
 * as a height FLOOR under the measured content (graphLayoutAttachment.ts,
 * LGraphNode.vue). clampNodeSize / refreshBatLayout below act on that.)
 *
 * None of the canvas editors implemented any of that, which produced two
 * distinct failures under 2.0:
 *
 *   • Roots with `min-height` (roto / animated_crop / animated_grade) rendered,
 *     but the node height and the widget height disagreed — a grey band below
 *     the editor, and dragging the node didn't resize the canvas.
 *   • Roots with only `height:100%` and NO height source (bat_crop,
 *     bat_ref_aligner, bat_frame_picker) had nothing to derive a height from in
 *     a 2.0 flex slot, so the editor collapsed to ~1px or vanished.
 *
 * bat_filename_prefix.js already solved this correctly for its small editor and
 * documents the key insight: if min !== max the widget is treated as "growable"
 * and expands to fill, producing a grey overflow rectangle. This module
 * generalises that fix.
 *
 * Usage
 * -----
 *   import { addBatDOMWidget, clampNodeSize } from "./bat_node_layout.js";
 *
 *   const w = addBatDOMWidget(node, "bat_roto_editor", "bat_roto_editor", el, {
 *       minWidth: 640,
 *       height: 540,          // number, or () => number for measured content
 *       growable: true,       // canvas editors: absorb extra node height
 *   });
 *   clampNodeSize(node, 640, 540);   // width only under Nodes 2.0
 *
 * Side effect worth knowing about: addBatDOMWidget() also marks the element for
 * bat_paste_guard.js, so a middle-click inside any BAT DOM widget cannot paste
 * clipboard nodes onto the graph. Editors that call addDOMWidget directly miss
 * that and have to mark themselves.
 */

import { app } from "../../scripts/app.js";
import { markBatWidget } from "./bat_paste_guard.js";

/**
 * Is the Vue (Nodes 2.0) renderer active?
 *
 * Read live rather than cached — the artist can toggle it in Settings without
 * reloading, and we want the next layout pass to be correct.
 */
export function vueNodesEnabled() {
    try {
        const v = app?.extensionManager?.setting?.get("Comfy.VueNodes.Enabled");
        if (typeof v === "boolean") return v;
    } catch (_) { /* setting store not ready */ }
    try {
        const v = app?.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled");
        if (typeof v === "boolean") return v;
    } catch (_) { /* older frontends */ }
    return false;
}

/**
 * addDOMWidget + the sizing contract BOTH renderers need.
 *
 * @param {object} node
 * @param {string} name        widget name
 * @param {string} type        widget type string
 * @param {HTMLElement} el     editor root element
 * @param {object} opts
 *   minWidth  {number}            hard floor on width (default 320)
 *   height    {number|Function}   design height, or () => measured height
 *   growable  {boolean}           true  → editor absorbs extra node height
 *                                 false → pin min===max (avoids the grey
 *                                         overflow rectangle; use for content
 *                                         whose height is exactly known)
 *   maxHeight {number|Function}   optional cap when growable. A function is
 *                                 re-read on every layout pass, so a
 *                                 collapsible editor can return its collapsed
 *                                 height (min === max pins it) and null when
 *                                 open (falls back to the GROW_FACTOR ceiling)
 *   onResize  {Function}          (w, h) called on every DOM box change —
 *                                 replaces the Nodes-1.0-only `onResize` node
 *                                 hook, and fires in BOTH renderers.
 *   ...rest                       forwarded to addDOMWidget options
 * @returns the created widget (or null if addDOMWidget threw)
 */
/**
 * Headroom for a growable widget with no explicit `maxHeight`: the artist can
 * drag an editor to this multiple of its design height, but the layout won't
 * expand it there on its own. Pass an explicit `maxHeight` to override.
 */
const GROW_FACTOR = 3;

/**
 * Stop anything stamping a fixed pixel width onto a widget.
 *
 * The frontend sizes a canvas-rendered DOM widget as
 * `(widget.width ?? node.width) - margin * 2` (DomWidgets.vue), and
 * `widget.width` is meant to be unset for our editors so it falls through to the
 * node's own width. But `WidgetLegacy.vue` assigns `widgetInstance.width = <its
 * container width>` on every draw, and the right-side parameters panel
 * (WidgetItem.vue) routes ANY widget type it doesn't recognise to that legacy
 * component — with no DOM-widget check, unlike the node renderer. So opening a
 * BAT node in the parameters panel once brands the widget with the PANEL's
 * width, and from then on the editor renders at that width on the graph: pinned
 * to the left edge of the node with dead space to its right, immune to resizing
 * the node. Measured on a 640-wide Roto node: widget.width 490, slot 470.
 *
 * A getter that always reports "unset" fixes it in both directions — the layout
 * falls back to the node width, and the legacy component's write becomes a
 * harmless no-op (it passes the width it measured straight into draw(), it never
 * reads the property back). Hit-testing (`widget.width || nodeWidth`) also wants
 * exactly this fallback.
 */
export function unpinWidgetWidth(w) {
    if (!w) return w;
    try {
        Object.defineProperty(w, "width", {
            configurable: true,
            get() { return undefined; },
            set(_v) { /* ignore — the node's width is the truth */ },
        });
    } catch (e) {
        console.error("[BAT.layout] could not unpin widget width:", e);
    }
    return w;
}

export function addBatDOMWidget(node, name, type, el, opts = {}) {
    const {
        minWidth = 320,
        height,
        growable = false,
        maxHeight = null,
        onResize = null,
        ...rest
    } = opts;

    const measure = typeof height === "function"
        ? height
        : () => (typeof height === "number" ? height : 240);

    let w = null;                   // the widget, once addDOMWidget returns
    const getMin = () => Math.max(1, Math.round(measure()));
    // The frontend places a DOM widget's element at its row's y + margin and
    // makes it (row height - 2 * margin) tall (DomWidgets). The editor's own
    // floor is its design height (the min-height published below), so the
    // row has to be that plus both margins: asking for the design height alone
    // left the editor 20 px taller than its slot, hanging 10 px past the
    // node's bottom edge (Crop, Frame Picker, Rescale, Despill). `w` is read
    // at call time; 10 is DOMWidgetImpl's default margin.
    const pad = () => 2 * (Number.isFinite(w?.margin) ? w.margin : 10);
    const getSlotMin = () => getMin() + pad();
    // A growable widget with no explicit cap used to advertise
    // Number.MAX_SAFE_INTEGER. Under Nodes 1.0 that was harmless — clampNodeSize
    // pinned node.size straight after. On earlier 2.0 builds height was derived
    // from this ceiling, so "unbounded" read as "absorb all available height" and
    // the node grew past the bottom of the viewport. Default to a multiple of the
    // design height instead: the node opens at its design size, the artist can
    // still drag it taller, and it never self-expands to fill the canvas. An
    // explicit maxHeight still wins. (On frontend 1.55 only the Nodes 1.0 layout
    // reads the ceiling — `_arrangeWidgets` — so there a node dragged past it
    // leaves a band below the editor; the Vue grid ignores it and just fills.)
    // `maxHeight` is resolved per call, not captured, so a collapsible editor
    // can hand back a different ceiling once it has been collapsed.
    const capOf = typeof maxHeight === "function" ? maxHeight : () => maxHeight;
    const getMax = growable
        ? () => {
            const cap = capOf();
            return (cap != null ? Math.round(cap) : Math.round(getMin() * GROW_FACTOR)) + pad();
        }
        : getSlotMin;                   // pinned: min === max

    try {
        w = node.addDOMWidget(name, type, el, {
            serialize: false,
            hideOnZoom: false,
            // Nodes 1.0 DOM widgets and the 2.0 DOMWidgetImpl default both read
            // these option callbacks.
            getMinHeight: getSlotMin,
            getMaxHeight: getMax,
            getHeight: getSlotMin,
            ...rest,
        });
    } catch (e) {
        console.error(`[BAT.layout] addDOMWidget failed for ${name}:`, e);
        return null;
    }

    // `options.serialize: false` above only keeps the editor out of the API
    // prompt. The WORKFLOW serialiser checks `widget.serialize` (frontend 1.55
    // LGraphNode serialiseWidgetValues, which the frontend's own preview
    // widgets set as well), so until this line every BAT editor wrote a ""
    // into widgets_values after its real values.
    //
    // Old saves keep that stale slot, and that is safe only because every BAT
    // DOM widget is the LAST widget on its node (tools/test_node_layout.py
    // checks each editor): positional restore walks the widgets, not the
    // values, so a trailing entry past the last serialised widget is never
    // read. Keep editors that way — a serialised widget added after a DOM
    // widget would load every pre-change save one slot out.
    if (rest.serialize !== true) {
        try { w.serialize = false; } catch (_) { /* frozen widget object */ }
    }

    // The editor spans the node, always — see unpinWidgetWidth().
    unpinWidgetWidth(w);

    // Mark the element so a middle-click inside it cannot paste the user's
    // clipboard nodes onto the graph. Done here rather than in each editor
    // because every BAT DOM widget goes through this function, so one line
    // covers the whole pack — including editors written after this one.
    // See bat_paste_guard.js for why the guard has to live on the document.
    markBatWidget(el);

    // Set computeLayoutSize explicitly so we never depend on the DOMWidgetImpl
    // default happening to consult our options. This mirrors what the frontend's
    // own video widget does.
    try {
        // maxHeight goes through getMax() so the growable-with-no-cap case
        // reports the same real ceiling as the option callbacks above. Returning
        // `undefined` here previously left the 2.0 layout with no ceiling at all,
        // which is the other half of the runaway-height bug.
        w.computeLayoutSize = () => {
            // Mirror the frontend DOMWidgetImpl's own first line. Overriding
            // computeLayoutSize replaces that check, so without it a widget
            // hidden by setBatWidgetHidden() would still claim its full height
            // from any layout pass that asks the widget directly.
            if (w.type === "hidden") return { minHeight: 0, maxHeight: 0, minWidth: 0 };
            return { minHeight: getSlotMin(), maxHeight: getMax(), minWidth };
        };
    } catch (_) { /* frozen widget object on some builds — options still apply */ }

    // Publish the CSS-var fallback the frontend reads when no getMinHeight /
    // getMaxHeight is supplied. Also gives the root an intrinsic height, which
    // is what the `height:100%`-only editors were missing.
    //
    // Re-runnable, so an editor whose height changes (a collapse) can republish
    // — refreshBatLayout() calls this. `force` is the difference between the
    // two callers: on the FIRST publish we must not stomp a min-height the
    // editor set in its own cssText (roto / animated_crop rely on theirs),
    // whereas on a re-measure the widget's contract is the newer truth.
    const publishVars = (force) => {
        // While the editor is maximised its root is out of the widget slot and
        // sized by the overlay (bat_fullscreen.js). Re-publishing the node's
        // design height here would put the floor back and stretch the editor
        // past the bottom of the overlay — and `force` is exactly the caller
        // that would win. The values are republished on the way out, by the
        // refreshBatLayout() in exit().
        if (el.dataset?.batFullscreen === "1") return;
        try {
            // The ceiling is published too. Previously only the pinned case set
            // it, so a growable editor gave the frontend a floor and no ceiling
            // — the CSS-var half of the runaway-height bug. (getMax() ===
            // getMin() in the pinned case, so this covers both.)
            el.style.setProperty("--comfy-widget-min-height", `${getSlotMin()}px`);
            el.style.setProperty("--comfy-widget-max-height", `${getMax()}px`);
            // A plain min-height so the element has a height source in ANY flex
            // context — this alone stops bat_crop / bat_ref_aligner collapsing.
            if (force || !el.style.minHeight) el.style.minHeight = `${getMin()}px`;
        } catch (_) {}
    };
    if (w) { try { w._batPublishVars = () => publishVars(true); } catch (_) {} }
    publishVars(false);

    // Replaces the Nodes-1.0-only `onResize` node callback (which never fires
    // under 2.0). Measuring the element works in both renderers and needs none
    // of the hardcoded chrome offsets (`node.size[0] - 45`) the editors used.
    if (onResize) {
        try {
            const ro = new ResizeObserver(() => {
                try { onResize(el.clientWidth, el.clientHeight); }
                catch (e) { console.error("[BAT.layout] onResize handler failed:", e); }
            });
            ro.observe(el);
            (node._batLayoutObservers ||= []).push(ro);
            // Disconnect with the node. disposeBatLayout was only called by
            // Framehold, so every other node's observer outlived it (each
            // Ctrl+Z rebuilds the whole graph, so they piled up). An
            // instance-level onRemoved, chained once, covers every caller.
            if (!node._batLayoutRemovedHooked) {
                node._batLayoutRemovedHooked = true;
                const prev = node.onRemoved;
                node.onRemoved = function () {
                    disposeBatLayout(this);
                    return prev?.apply(this, arguments);
                };
            }
        } catch (_) { /* no ResizeObserver: sizes stay at their initial values */ }
    }

    return w;
}

/**
 * Re-measure a BAT DOM widget after its height changed (a collapse, or content
 * that grew), in both renderers.
 *
 * The recipe is the frontend's own — `LGraphNode.toggleAdvanced()` does exactly
 * this when it shows or hides widget rows at runtime:
 *
 *   graph.incrementVersion()   → the Vue layer's reactivity trigger; without it
 *                                Nodes 2.0 keeps the height it last derived.
 *   expandToFitContent()       → grows node.size to the new content...
 *   setDirtyCanvas(true, true) → ...and repaints.
 *
 * with one addition: `expandToFitContent` only ever GROWS (it is a pair of
 * Math.max), so collapsing needs an explicit shrink to `computeSize()`.
 *
 * Under Nodes 2.0 growing needs no write — the DOM content pushes the node
 * taller by itself — but shrinking does: node.size is the stored height FLOOR
 * the Vue node keeps under its content (`min-h-(--node-height)`), so a node that
 * was loaded from a workflow or dragged taller kept its old height after a
 * collapse, with an empty band below. Lowering the floor is always safe there:
 * the rendered size is max(stored, measured content).
 *
 * @param {object} node
 * @param {object} widget  the widget whose height changed (optional)
 * @param {object} opts    { shrink: true } to let the node get smaller
 */
export function refreshBatLayout(node, widget, opts = {}) {
    if (!node) return;
    try { widget?._batPublishVars?.(); } catch (_) {}
    try { node.graph?.incrementVersion?.(); } catch (_) {}
    if (vueNodesEnabled()) {
        if (opts.shrink) {
            try {
                const natural = node.computeSize?.() || node.size;
                const h = Math.min(node.size[1], natural[1]);
                if (h < node.size[1]) {
                    if (typeof node.setSize === "function") node.setSize([node.size[0], h]);
                    else node.size = [node.size[0], h];
                }
            } catch (e) {
                console.error("[BAT.layout] refreshBatLayout shrink failed:", e);
            }
        }
    } else {
        try {
            const natural = node.computeSize?.() || node.size;
            const h = opts.shrink ? natural[1] : Math.max(node.size[1], natural[1]);
            const w = Math.max(node.size[0], natural[0]);
            if (typeof node.setSize === "function") node.setSize([w, h]);
            else node.size = [w, h];
        } catch (e) {
            console.error("[BAT.layout] refreshBatLayout resize failed:", e);
        }
    }
    node.setDirtyCanvas?.(true, true);
}

/**
 * Hide or show a BAT DOM widget outright, the way the frontend hides a widget
 * row: `hidden` is what litegraph's getLayoutWidgets() / isWidgetVisible() and
 * the canvas DOM-overlay's updateWidgets() both filter on, and `type =
 * "hidden"` is what the Nodes 2.0 DOMWidgetImpl keys its zero-size rule on.
 * Neither alone is enough — see the same three-way hide applied to ordinary
 * widgets in bat_video_combine.js.
 *
 * If you want to keep a visible header when collapsed, don't use this — give
 * the widget a `height` function that returns the header height instead, which
 * is what bat_framehold.js does.
 */
export function setBatWidgetHidden(node, widget, hidden) {
    if (!widget) return;
    if (hidden) {
        if (widget._batOpenType == null) widget._batOpenType = widget.type;
        widget.type = "hidden";
        widget.hidden = true;
        widget.computeSize = () => [0, -4];
    } else {
        widget.type = widget._batOpenType ?? widget.type;
        widget.hidden = false;
        delete widget.computeSize;
    }
    if (widget.element) widget.element.style.display = hidden ? "none" : "";
    refreshBatLayout(node, widget, { shrink: hidden });
}

/**
 * Clamp the node's size. Under Nodes 2.0 only the WIDTH floor applies.
 *
 * The height there comes from the DOM (the editor's CSS min-height), and the
 * stored height is only a floor under it, so it is left alone. The width is not:
 * the Vue node is exactly `node.size[0]` wide, and core sizes a new node
 * (setInitialSize) in its constructor — before onNodeCreated has added the
 * editor — so skipping this left a freshly placed 640-wide editor squeezed into
 * a ~250 px node until the workflow was reloaded. A width written here, before
 * the node is added, seeds its layout-store rect.
 *
 * Use this in place of every post-addDOMWidget `this.size = [...]`.
 */
export function clampNodeSize(node, minW, minH) {
    const vue = vueNodesEnabled();
    try {
        const w = Math.max(minW || 0, node.size?.[0] || 0);
        const h = vue ? (node.size?.[1] || 0) : Math.max(minH || 0, node.size?.[1] || 0);
        if (vue && w === node.size?.[0]) return;
        if (typeof node.setSize === "function") node.setSize([w, h]);
        else node.size = [w, h];
        node.setDirtyCanvas?.(true, true);
    } catch (e) {
        console.error("[BAT.layout] clampNodeSize failed:", e);
    }
}

/** Disconnect layout observers (called from the lifecycle teardown). */
export function disposeBatLayout(node) {
    for (const ro of node?._batLayoutObservers || []) {
        try { ro.disconnect(); } catch (_) {}
    }
    if (node) node._batLayoutObservers = [];
}

/**
 * A key pressed in a dropdown inside a BAT editor: the dropdown keeps its own
 * keys (the editor skips it), but Delete / Backspace must not go on to core,
 * whose keybinding deletes the selected node, which is the editor's own node
 * (quality pass check 13: Roto lost its whole node after a view pick). The
 * default isn't prevented, so the dropdown itself still gets them; every other
 * key (arrows, Ctrl+Z, Ctrl+S) goes on as before.
 */
export function keepFromCore(e) {
    if (e.key === "Delete" || e.key === "Backspace") e.stopPropagation();
}
