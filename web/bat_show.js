/**
 * BAT — 🦇 Show Any / 🦇 Show Tensor Shape front-end.
 *
 * One read-only <pre> DOM widget per node, filled from the `ui.text` the
 * Python side returns. Both nodes share this file because the only difference
 * between them is what the backend puts in that string.
 *
 * Why a DOM widget and not a multiline STRING widget: a STRING widget
 * serialises into `widgets_values`, so a 4000-character tensor dump would be
 * written into the saved workflow and reloaded forever after. This readout is
 * transient by nature — it belongs to the last run, not to the document.
 * `addBatDOMWidget` also pins the pack's layout/teardown behaviour, so the
 * panel resizes with the node and is disposed with it.
 *
 * What the panel adds to the backend's text:
 *   - the reason a value is missing, read off the graph: the backend only
 *     knows "no value arrived", the frontend can see whether the source is
 *     unwired, muted, bypassed or an empty subgraph input. A bypassed source
 *     that did pass something is flagged too: for an any-type input the
 *     frontend hands over whatever the bypassed node was fed in the same slot,
 *     whatever its type (bypass a VAE Decode and you are shown the latent).
 *   - list runs labelled [0], [1]… (ComfyUI runs the node once per item and
 *     hands back one text each);
 *   - a display cap (DISPLAY_CAP characters) and a Copy button that copies
 *     everything the backend sent.
 *
 * Retro-compat: the readouts used to have an `enabled` toggle (see
 * bat_show.py's docstring). `configure()` turns a readout saved *off* into a
 * bypassed one and drops the stale slot, before LiteGraph deals the values out.
 *
 * Surviving undo: Ctrl+Z in ComfyUI is a full `loadGraphData`, which throws
 * away every node object and builds new ones — so the text from the last run
 * would vanish even though the run is still valid. `batReplayLastExecution`
 * (bat_lifecycle.js) replays the last payload once the graph is configured,
 * keyed per graph — same as the other BAT previews. (This file used to keep
 * its own node.id-keyed map and replay it from onNodeCreated, but the id is
 * not assigned until after onNodeCreated, so that lookup never hit.)
 *
 * 🦇 WAN Context Calculator reuses the panel for its report.
 */

import { app } from "../../scripts/app.js";
import { addBatDOMWidget, clampNodeSize, refreshBatLayout } from "./bat_node_layout.js";
import { batReplayLastExecution } from "./bat_lifecycle.js";

const NODE_TYPES = ["Bat_ShowAny", "Bat_ShowTensorShape", "Bat_WanContextCalculator"];
/** The two readouts that used to carry the `enabled` toggle. */
const READOUTS = ["Bat_ShowAny", "Bat_ShowTensorShape"];
const PLACEHOLDER = "— not run yet —";
/** Characters drawn in the panel; Copy still copies the full text. */
const DISPLAY_CAP = 20000;
/** A freshly placed node: wide enough for its title and a line of text.
 * Only a floor, applied before configure(), so saved sizes win. */
const DEFAULT_SIZE = [400, 220];

// LiteGraph node modes (LGraphEventMode).
const MODE_ALWAYS = 0;
const MODE_NEVER = 2;   // muted
const MODE_BYPASS = 4;

function buildPanel(node) {
    // A column: a slim header row holding Copy, then the text filling the rest.
    // Flex with min-height 0 is what keeps the text box inside the node at any
    // size (height:100% under an extra row overflowed the node's bottom edge),
    // and the header keeps Copy off the text instead of floating over it.
    const wrap = document.createElement("div");
    Object.assign(wrap.style, {
        display: "flex",
        flexDirection: "column",
        gap: "3px",
        width: "100%",
        height: "100%",
        boxSizing: "border-box",
        overflow: "hidden",
    });
    const header = document.createElement("div");
    Object.assign(header.style, {
        display: "flex",
        justifyContent: "flex-end",
        flex: "0 0 auto",
    });

    const el = document.createElement("pre");
    Object.assign(el.style, {
        margin: "0",
        padding: "6px 8px",
        overflow: "auto",
        width: "100%",
        flex: "1 1 auto",
        minHeight: "0",
        boxSizing: "border-box",
        whiteSpace: "pre-wrap",
        wordBreak: "break-word",
        font: "11px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
        color: "var(--input-text, #ddd)",
        background: "var(--comfy-input-bg, #1a1a1a)",
        border: "1px solid var(--border-color, #333)",
        borderRadius: "4px",
        userSelect: "text",
        cursor: "text",
    });
    el.textContent = PLACEHOLDER;

    const copy = document.createElement("button");
    copy.type = "button";
    copy.textContent = "Copy";
    copy.title = "Copy the full text (not only what the panel shows)";
    Object.assign(copy.style, {
        padding: "1px 8px",
        font: "10px/1.6 sans-serif",
        color: "var(--input-text, #ddd)",
        background: "var(--comfy-menu-bg, #2a2a2a)",
        border: "1px solid var(--border-color, #444)",
        borderRadius: "3px",
        cursor: "pointer",
        opacity: "0.75",
    });
    // Keep the click away from the canvas, which would otherwise start a drag.
    copy.addEventListener("pointerdown", (e) => e.stopPropagation());
    copy.addEventListener("click", (e) => {
        e.stopPropagation();
        copyText(node._batShowFull ?? el.textContent, copy);
    });

    header.appendChild(copy);
    wrap.appendChild(header);
    wrap.appendChild(el);

    const widget = addBatDOMWidget(node, "bat_show_text", "bat_show", wrap, {
        minWidth: 240,
        height: 144,             // header row (Copy) + ~120 px of text
        growable: true,
        maxHeight: 520,
    });

    node._batShowEl = el;
    node._batShowWidget = widget;
    return widget;
}

/** Clipboard write, with a fallback for plain-http origins (no clipboard API). */
async function copyText(text, button) {
    let ok = false;
    try {
        if (navigator.clipboard?.writeText) {
            await navigator.clipboard.writeText(text);
            ok = true;
        }
    } catch (_) { /* fall back below */ }
    if (!ok) {
        try {
            const ta = document.createElement("textarea");
            ta.value = text;
            Object.assign(ta.style, { position: "fixed", opacity: "0", left: "-9999px" });
            document.body.appendChild(ta);
            ta.select();
            ok = document.execCommand("copy");
            ta.remove();
        } catch (_) { ok = false; }
    }
    if (button) {
        button.textContent = ok ? "Copied" : "Copy failed";
        setTimeout(() => { button.textContent = "Copy"; }, 1200);
    }
}

function render(node, text) {
    const el = node?._batShowEl;
    if (!el) return;
    const full = (text == null || text === "") ? PLACEHOLDER : String(text);
    node._batShowFull = full;
    el.textContent = full.length > DISPLAY_CAP
        ? `${full.slice(0, DISPLAY_CAP)}\n\n… showing the first ${DISPLAY_CAP.toLocaleString()} `
          + `of ${full.length.toLocaleString()} characters. Copy copies all of them.`
        : full;
    // Scroll back to the top: on a re-run you want the start of the new value,
    // not wherever you happened to have scrolled for the previous one.
    el.scrollTop = 0;
    try {
        refreshBatLayout(node, node._batShowWidget);
    } catch (e) {
        // Layout is cosmetic — never let it break the readout itself.
        console.warn("[BAT.show] layout refresh failed:", e);
    }
}

/**
 * litegraph has moved links between a plain object and a Map; since 1.49
 * `graph.links[id]` is silently undefined, so ask getLink() first.
 */
function getLink(graph, id) {
    if (id == null || !graph) return null;
    return graph.getLink?.(id) ?? graph.links?.get?.(id) ?? graph.links?.[id] ?? null;
}

function nodeName(n) {
    return `"${n?.title || n?.type || `#${n?.id}`}"`;
}

/**
 * What feeds this readout's `value` socket in the graph right now:
 * {kind: "unwired" | "subgraph_input" | "muted" | "bypassed" | "node" | "unknown"}.
 */
function describeSource(node) {
    const index = node.inputs?.findIndex((i) => i?.name === "value") ?? -1;
    if (index === -1) return { kind: "unwired" };
    const graph = node.graph;
    // getInputLink() is the 1.58 way; reading `input.link` logs a deprecation.
    const link = node.getInputLink
        ? node.getInputLink(index)
        : getLink(graph, node.inputs[index].link);
    if (!link) return { kind: "unwired" };
    // A link from the subgraph's own input node (litegraph's SUBGRAPH_INPUT_ID).
    if (link.originIsIoNode || link.origin_id === -10) {
        const io = graph?.inputs?.[link.origin_slot];
        return { kind: "subgraph_input", name: io?.label || io?.name || `#${link.origin_slot}` };
    }
    const src = graph?.getNodeById?.(link.origin_id);
    if (!src) return { kind: "unknown" };
    if (src.mode === MODE_NEVER) return { kind: "muted", node: src };
    if (src.mode === MODE_BYPASS) return { kind: "bypassed", node: src };
    return { kind: "node", node: src };
}

/** The specific reason for "no value arrived", or null to keep the backend's. */
function absentReason(src) {
    switch (src?.kind) {
        case "unwired":
            return "nothing to show: the input is not connected";
        case "muted":
            return `nothing to show: the source node ${nodeName(src.node)} is muted`;
        case "bypassed":
            return `nothing to show: the source node ${nodeName(src.node)} is bypassed `
                 + "and has nothing to pass through";
        case "subgraph_input":
            return `nothing to show: the subgraph input "${src.name}" has nothing `
                 + "connected outside (or its source is muted)";
        default:
            return null;
    }
}

/** ComfyUI hands `ui.text` back as an array of strings, one per list item. */
function textFromMessage(node, message) {
    const t = message?.text;
    if (t == null) return null;
    if (!READOUTS.includes(node?.comfyClass ?? node?.type)) {
        return Array.isArray(t) ? t.join("\n") : String(t);
    }
    const texts = Array.isArray(t) ? t.map(String) : [String(t)];
    const states = Array.isArray(message?.bat_show_state) ? message.bat_show_state : [];

    let src = null;
    try { src = describeSource(node); } catch (_) { src = null; }

    const parts = texts.map((txt, i) =>
        (states[i] === "absent" && absentReason(src)) || txt);
    let body = parts.length > 1
        ? parts.map((p, i) => `[${i}] ${p}`).join("\n\n")
        : (parts[0] ?? "");
    if (src?.kind === "bypassed" && states.some((s) => s === "value" || s === "empty")) {
        body = `⚠ the source node ${nodeName(src.node)} is bypassed: showing what it passes `
             + `through, which may not be the type you expect\n\n${body}`;
    }
    return body;
}

/**
 * Old workflows saved the `enabled` toggle: a BOOLEAN first in
 * `widgets_values`, and (frontend >= 1.16) a widget socket named `enabled`
 * ahead of `value` in `inputs`. Rewrite both before LiteGraph applies them.
 * A readout saved off comes back bypassed, which is what the toggle was
 * approximating. Returns true when it changed something.
 */
function migrateLegacyToggle(info) {
    if (!info || typeof info !== "object") return false;
    let changed = false;
    const v = info.widgets_values;
    if (Array.isArray(v) && typeof v[0] === "boolean") {
        if (v[0] === false && (info.mode == null || info.mode === MODE_ALWAYS)) {
            info.mode = MODE_BYPASS;
        }
        info.widgets_values = v.slice(1);
        changed = true;
    }
    if (Array.isArray(info.inputs)) {
        const idx = info.inputs.findIndex((i) => i?.name === "enabled");
        if (idx !== -1) {
            info.inputs = info.inputs.filter((_, i) => i !== idx);
            changed = true;
        }
    }
    return changed;
}

/**
 * After a migrated configure: the saved link into `value` still names the old
 * socket index (1, behind `enabled`). Point it at the socket's index now.
 */
function relinkInputs(node) {
    const graph = node.graph;
    (node.inputs || []).forEach((input, i) => {
        // getInputLink(i) resolves the socket's link id, so it finds the link
        // even though its target_slot is the stale one being fixed here.
        const link = node.getInputLink ? node.getInputLink(i) : getLink(graph, input?.link);
        if (link && link.target_id === node.id && link.target_slot !== i) link.target_slot = i;
    });
}

app.registerExtension({
    name: "BAT.ShowNodes",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!NODE_TYPES.includes(nodeData?.name)) return;

        if (READOUTS.includes(nodeData.name)) {
            // Must run before LiteGraph deals `widgets_values` out; onConfigure
            // is too late.
            const configure = nodeType.prototype.configure;
            nodeType.prototype.configure = function (info) {
                let migrated = false;
                try {
                    migrated = migrateLegacyToggle(info);
                } catch (e) {
                    console.warn("[BAT.show] could not migrate the old 'enabled' toggle:", e);
                }
                const r = configure.apply(this, arguments);
                if (migrated) {
                    try {
                        relinkInputs(this);
                    } catch (e) {
                        console.warn("[BAT.show] could not re-point the value link:", e);
                    }
                }
                return r;
            };
        }

        // Replays the last run's payload after an undo/redo rebuilds the graph.
        batReplayLastExecution(nodeType);

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            try {
                buildPanel(this);
                // Runs before configure(): a saved workflow's own size is
                // applied afterwards, so this only shapes a new node.
                clampNodeSize(this, DEFAULT_SIZE[0], DEFAULT_SIZE[1]);
            } catch (e) {
                console.error("[BAT.show] could not build panel:", e);
            }
            return r;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted ? onExecuted.apply(this, arguments) : undefined;
            try {
                const text = textFromMessage(this, message);
                if (text != null) render(this, text);
            } catch (e) {
                console.error("[BAT.show] could not render payload:", e);
            }
            return r;
        };
    },
});

console.log("[BAT.show] module loaded");
