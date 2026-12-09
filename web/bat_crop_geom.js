// Crop-rect geometry shared by the 🦇 Crop and 🦇 Animated Crop editors.
//
// constrainRotatedXY mirrors bat_crop.constrain_rotated_rect, which the
// backend applies to every rotated rect when "constrain to canvas" is on.
// The editors used to skip rotated rects, so a rotated box could be dragged
// off the plate while the render slid it back inside: the canvas showed one
// framing and the output another. Keep the two in step (tests/verify_crop_wysiwyg.py
// compares them).

// Python's round(): halves go to the even neighbour (Math.round sends them up).
export function roundHalfEven(v) {
    const f = Math.floor(v);
    const d = v - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
}

// Axis-aligned bounding-box size of a w×h rect rotated by angleDeg.
export function rotatedBBoxSize(w, h, angleDeg) {
    const a = angleDeg * Math.PI / 180;
    const c = Math.abs(Math.cos(a)), s = Math.abs(Math.sin(a));
    return [Math.abs(w) * c + Math.abs(h) * s, Math.abs(w) * s + Math.abs(h) * c];
}

// Slide a rotated rect so its rotated bounding box stays on a W×H canvas,
// without changing its size or angle; centred on an axis it can't fit.
// Returns the corrected integer top-left { x, y }.
export function constrainRotatedXY(x, y, w, h, angleDeg, W, H) {
    const [bw, bh] = rotatedBBoxSize(w, h, angleDeg);
    let cx = roundHalfEven(x) + w / 2;
    let cy = roundHalfEven(y) + h / 2;
    cx = bw <= W ? Math.min(Math.max(cx, bw / 2), W - bw / 2) : W / 2;
    cy = bh <= H ? Math.min(Math.max(cy, bh / 2), H - bh / 2) : H / 2;
    return { x: roundHalfEven(cx - w / 2), y: roundHalfEven(cy - h / 2) };
}

// Slide an axis-aligned rect onto a W×H canvas the way bat_crop.py's
// constrained path does: the origin moves so the rect fits, and only a rect
// wider/taller than the canvas is narrowed. The editor used to SHRINK it
// instead (x → min(x, W−1), w → W−x), so a template box run on a smaller
// plate was rewritten into a 1-px sliver after the first run.
export function constrainAxisRect(x, y, w, h, W, H) {
    x = Math.max(0, Math.min(x, Math.max(0, W - w)));
    y = Math.max(0, Math.min(y, Math.max(0, H - h)));
    return { x, y, w: Math.max(1, Math.min(w, W - x)), h: Math.max(1, Math.min(h, H - y)) };
}
