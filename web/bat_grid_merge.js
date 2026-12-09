/**
 * 🦇 Video Grid Merge — show the merge's warning on the node.
 *
 * Tiles a model cropped (a VAE trimming 216 to 208 rows, snap_to off) merge as
 * an uneven scale: the frame comes back shorter and the tiles shift. The node
 * still runs, and returns the reason as `bat_warning` (bat_grid_merge.py) so
 * the artist sees it as a toast naming the node, not only in the server log.
 * Same pattern as 🦇 Video Loader (web/bat_video_loader.js).
 */

import { app } from "../../scripts/app.js";

const NODE_TYPE = "Bat_GridMerge";

app.registerExtension({
    name: "BAT.GridMerge",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted ? onExecuted.apply(this, arguments) : undefined;
            const w = message?.bat_warning;
            const text = Array.isArray(w) ? w.join(" ") : w;
            if (text) {
                try {
                    app.extensionManager?.toast?.add?.({
                        severity: "warn",
                        // The node's own title only when the artist renamed it.
                        summary: (this.title && !/Video Grid Merge$/.test(this.title))
                            ? `🦇 Video Grid Merge · ${this.title}` : "🦇 Video Grid Merge",
                        detail: text, life: 10000,
                    });
                } catch (_) { /* no toast service: the console line below stays */ }
                console.warn(`[Bat_GridMerge #${this.id}] ${text}`);
            }
            return r;
        };
    },
});
