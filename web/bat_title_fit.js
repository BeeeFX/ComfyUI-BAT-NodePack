/**
 * BAT — a new node is at least as wide as its title.
 *
 * Nodes without an editor open at ComfyUI's default width, which cut longer
 * titles: "🦇 List Le…", "🦇 List Ba…", "🦇 SAM 3.1 Track (int…". This widens a
 * freshly created BAT node to fit its title. It is a floor applied in
 * onNodeCreated, before configure(): a saved workflow's own size is applied
 * afterwards and wins, and a node that is already wider is left alone.
 */

import { app } from "../../scripts/app.js";
import { clampNodeSize } from "./bat_node_layout.js";

let measureCtx = null;

/** Width in px of `text` in the node-title font. */
export function titleWidth(text) {
    try {
        measureCtx ||= document.createElement("canvas").getContext("2d");
        const size = (globalThis.LiteGraph?.NODE_TEXT_SIZE) || 14;
        measureCtx.font = `${size}px Inter, Arial, sans-serif`;
        return measureCtx.measureText(String(text || "")).width;
    } catch (_) {
        return String(text || "").length * 8;
    }
}

/** Room around the title: the collapse dot on the left, padding on the right. */
const TITLE_CHROME = 64;

app.registerExtension({
    name: "BAT.TitleFit",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!String(nodeData?.name || "").startsWith("Bat_")) return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            try {
                const need = Math.ceil(titleWidth(this.title || nodeData.display_name || "") + TITLE_CHROME);
                if (need > (this.size?.[0] || 0)) clampNodeSize(this, need, 0);
            } catch (e) {
                console.warn("[BAT.title] could not size the node to its title:", e);
            }
            return r;
        };
    },
});
