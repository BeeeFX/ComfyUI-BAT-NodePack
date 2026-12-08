/**
 * Bat Batch Format — widget visibility.
 *
 * `target_num_frames` is only meaningful in one combination: mode is
 * "specific_num_frames" AND auto_target_frames is off. In every other state
 * it is dead UI that invites people to type a number that does nothing, so
 * it is collapsed out of the node.
 *
 * `auto_target_frames` itself is only meaningful in "specific_num_frames"
 * mode, so it hides in the other two modes for the same reason.
 *
 * `pad_frames` is live in both "arbitrary_pad" (exact pad) and
 * "nearest_compatible" (minimum pad, applied before the grid snap); it is
 * dead only in "specific_num_frames", where the target sets the length.
 *
 * `model` and `round_up` pick and snap to the model's frame grid, which only
 * happens in "nearest_compatible" and in "specific_num_frames" with
 * auto_target_frames on. Elsewhere they hide.
 *
 * `grey_value` is the grey of grey_inpaint padding, but also of the frames
 * made up when no image is connected and of the grey control_video. It hides
 * only when none of those can happen: repeat_edge padding, an image wired
 * in, and nothing reading control_video.
 *
 * Height: a change the artist makes re-fits the node to its visible rows. On
 * load the saved height is kept (only grown if the rows need more), so a node
 * someone sized by hand doesn't snap back every time the workflow opens.
 *
 * Hiding uses the pack's usual approach (type/computeSize/draw/hidden), which
 * removes the row from layout rather than just blanking it — see the `state`
 * widget in bat_animated_grade.js.
 */

import { app } from "../../scripts/app.js";
import { inputConnected, outputNodes } from "./bat_links.js";

const NODE_TYPE = "Bat_BatchFormat";

function setHidden(node, widget, hidden) {
    if (!widget) return;
    if (hidden) {
        if (widget._batOrigType === undefined) {
            widget._batOrigType = widget.type;
            widget._batOrigComputeSize = widget.computeSize;
            widget._batOrigDraw = widget.draw;
        }
        widget.type = "hidden";
        widget.computeSize = () => [0, -4];
        widget.draw = () => {};
        widget.hidden = true;
    } else if (widget._batOrigType !== undefined) {
        widget.type = widget._batOrigType;
        widget.computeSize = widget._batOrigComputeSize;
        widget.draw = widget._batOrigDraw;
        widget.hidden = false;
    }
}

const W = (node, name) => node.widgets?.find(w => w.name === name);
const slotOf = (list, name) => (list ?? []).findIndex(s => s?.name === name);

function syncVisibility(node, { keepHeight = null } = {}) {
    const mode = W(node, "mode");
    const auto = W(node, "auto_target_frames");
    const target = W(node, "target_num_frames");
    if (!mode || !auto || !target) return;

    const isSpecific = mode.value === "specific_num_frames";
    const usesGrid = mode.value === "nearest_compatible" || (isSpecific && auto.value === true);
    setHidden(node, auto, !isSpecific);
    setHidden(node, target, !isSpecific || auto.value === true);
    setHidden(node, W(node, "pad_frames"), isSpecific);
    setHidden(node, W(node, "model"), !usesGrid);
    setHidden(node, W(node, "round_up"), !usesGrid);

    const greyPad = W(node, "pad_method")?.value === "grey_inpaint";
    const imageWired = inputConnected(node, slotOf(node.inputs, "image"));
    const controlRead = outputNodes(node, slotOf(node.outputs, "control_video")).length > 0;
    setHidden(node, W(node, "grey_value"), !greyPad && imageWired && !controlRead);

    // Re-fit: the node keeps its old height otherwise, leaving a dead band
    // where the collapsed rows used to be. On load, `keepHeight` is the height
    // saved in the workflow (not the current one: the frontend has grown the
    // node while every row was still showing), kept if the rows fit in it.
    const min = node.computeSize?.();
    if (min) {
        const h = keepHeight != null ? Math.max(keepHeight, min[1]) : min[1];
        node.setSize([Math.max(node.size[0], min[0]), h]);
    }
    node.setDirtyCanvas?.(true, true);
}

/** Wrap a widget callback so ours runs after the original, never instead. */
function chain(widget, node) {
    const orig = widget.callback;
    widget.callback = function (...args) {
        const r = orig ? orig.apply(this, args) : undefined;
        syncVisibility(node);
        return r;
    };
}

app.registerExtension({
    name: "Bat.BatchFormat",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            for (const name of ["mode", "auto_target_frames", "pad_method"]) {
                const w = W(this, name);
                if (w) chain(w, this);
            }
            syncVisibility(this);
            return r;
        };

        // Wiring image or control_video changes whether grey_value matters.
        // An edit re-fits the node; links restored while a workflow loads
        // (app.configuringGraph) keep the saved height.
        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const r = onConnectionsChange ? onConnectionsChange.apply(this, arguments) : undefined;
            syncVisibility(this, { keepHeight: app.configuringGraph ? (this._batSavedH ?? null) : null });
            return r;
        };

        // configure() restores serialised widget values after onNodeCreated,
        // so a workflow loaded with auto off would otherwise come back with
        // target_num_frames still collapsed.
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            this._batSavedH = Array.isArray(info?.size) ? info.size[1] : null;
            syncVisibility(this, { keepHeight: this._batSavedH });
            // Links are restored after configure(): check grey_value again
            // once they are there, still keeping the saved height.
            queueMicrotask(() => syncVisibility(this, { keepHeight: this._batSavedH }));
            return r;
        };
    },
});
