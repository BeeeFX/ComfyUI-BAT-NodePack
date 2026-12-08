/**
 * BAT — graph connectivity reads that don't trip frontend deprecations.
 *
 * Frontend 1.58 deprecates reading `input.link`, `output.links` and
 * `LGraphCanvas.selected_nodes`; each read logs a warning, and the fields are
 * slated to go. The replacements (`getInputLink`, `isInputConnected`,
 * `isOutputConnected`, `getOutputNodes`, `graph.getLink`, `selectedItems`)
 * already exist on 1.52 (ComfyUI 0.37), so these helpers use them first and
 * only fall back to the old fields on a frontend that lacks them.
 *
 * No side effects at import: ComfyUI loads every web/*.js as an extension.
 */

/** The link object feeding input `slot`, or null. */
export function inputLink(node, slot) {
    if (!node || slot == null || slot < 0) return null;
    if (typeof node.getInputLink === "function") {
        try {
            return node.getInputLink(slot) ?? null;
        } catch (_) {
            return null;        // 1.58 throws NullGraphError on a node outside a graph
        }
    }
    return graphLink(node.graph, node.inputs?.[slot]?.link);
}

/** Whether input `slot` is wired. */
export function inputConnected(node, slot) {
    if (!node || slot == null || slot < 0) return false;
    if (typeof node.isInputConnected === "function") {
        try {
            return !!node.isInputConnected(slot);
        } catch (_) {
            return false;
        }
    }
    return node.inputs?.[slot]?.link != null;
}

/** The link feeding the input called `name`, or null. */
export function namedInputLink(node, name) {
    const slot = node?.inputs?.findIndex((i) => i?.name === name) ?? -1;
    return inputLink(node, slot);
}

/** A link by id, whichever way the graph stores them. */
export function graphLink(graph, id) {
    if (id == null || !graph) return null;
    return graph.getLink?.(id) ?? graph.links?.get?.(id) ?? graph.links?.[id] ?? null;
}

/** The nodes output `slot` feeds (deduplicated), or []. */
export function outputNodes(node, slot) {
    if (!node || slot == null || slot < 0) return [];
    if (typeof node.getOutputNodes === "function") {
        try {
            return [...new Set(node.getOutputNodes(slot) ?? [])];
        } catch (_) {
            return [];
        }
    }
    const out = [];
    for (const id of node.outputs?.[slot]?.links ?? []) {
        const l = graphLink(node.graph, id);
        const n = l && node.graph?.getNodeById?.(l.target_id);
        if (n && !out.includes(n)) out.push(n);
    }
    return out;
}

/** The selected nodes (not groups or reroutes). */
export function selectedNodes(canvas) {
    const items = canvas?.selectedItems;
    if (items) {
        const LGraphNode = globalThis.LiteGraph?.LGraphNode;
        return [...items].filter((it) => (LGraphNode ? it instanceof LGraphNode : it && "widgets" in it && "inputs" in it));
    }
    return Object.values(canvas?.selected_nodes ?? {});
}
