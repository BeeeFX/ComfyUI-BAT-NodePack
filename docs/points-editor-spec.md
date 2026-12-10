# 🦇 Points Editor: behaviour spec

What the Points Editor does, written from its behaviour so it can be re-implemented from this page alone. Its first implementation (`bat_points_editor.py`, `web/bat_points_editor/`) began as a fork of KJNodes' PointsEditor (GPL-3.0). It was replaced, in four steps, by an implementation written for this pack (MIT) on BAT's own helpers: `bat_points_editor.py`, `web/bat_point_canvas.js`, `web/bat_points_editor.js`, `web/bat_media_helpers.js`. The forked files are gone.

The same canvas serves **🦇 Points Editor**, **🦇 SeC Segmenter** (its prompt editor), and, through a few shared helpers, **🦇 SAM 3.1 Segmenter**.

## 1. What must not change (saved workflows)

Node key `Bat_PointsEditor`, and these widgets, in this order, with these values:

| Widget | Visible | Saved value |
|---|---|---|
| `points_store` | hidden | JSON `{"positive": [{x, y}, …], "negative": [{x, y}, …]}`: the editor's own copy |
| `coordinates` | hidden | JSON `[{x, y}, …]`: positive points, image pixels |
| `neg_coordinates` | hidden | JSON `[{x, y}, …]`: negative points |
| `bbox_store` | hidden | JSON `[{startX, startY, endX, endY}]`: the editor's own copy of the box |
| `bboxes` | hidden | JSON `[{startX, startY, endX, endY}]`, or `[{}]` when there is no box |
| `bbox_format` | yes | `xyxy` / `xywh` |
| `width`, `height` | yes | the coordinate space: the plate's size in pixels (8 … 16384) |
| `normalize` | yes | boolean |
| optional input `bg_image` | | IMAGE |

- Points and box corners are in **plate pixels** (the `width` × `height` space), never in preview or display pixels.
- 🦇 SeC Segmenter stores its prompts in widgets of the same names and formats.
- **Background image.** Old saves may carry `node.properties.imgData`, an object holding the plate: `{base64, type}` (a pasted or loaded image) or `{filename}` (a file in ComfyUI's temp folder), with its size in `origWidth` / `origHeight`. It must still be read when present. New saves must not write it (decision D2): the picture comes from the preview cache or the next run.

## 2. Outputs (Python)

`positive_coords`, `negative_coords` (JSON strings), `bbox` (BBOX), `bbox_mask` (MASK), `cropped_image` (IMAGE). The goldens in `tests/fixtures/points_editor_golden.json` (`tests/verify_points_editor_golden.py`) pin all of these.

- **Points.** Rounded to integer pixels. With `normalize`, x / width and y / height (floats).
- **Negative points.** Always a JSON list, `[]` when there are none.
- **Boxes.** Every entry of `bboxes` that has all four fields. Corners are normalised (a box drawn backwards gives the same box) and converted to int. `xyxy` gives `(x_min, y_min, x_max, y_max)`; `xywh` gives `(x_min, y_min, w, h)`.
- **Mask.** `(1, height, width)` float, 1 inside every box (end-exclusive slices), 0 elsewhere.
- **Crop.**
  - With `bg_image` and at least one box: `bg_image` cropped to the **first** box (`[y_min:y_max, x_min:x_max]`, always from the xyxy corners).
  - With `bg_image` and no box: `bg_image` unchanged.
  - Without `bg_image`: zeros `(1, height, width, 3)`.
- **Nothing on the canvas** (no positive point and no box): a clear error asking for a point or a box. A box alone is valid (a SAM prompt).
- **Editor payload** (when `bg_image` is wired). The first frame goes to the editor as a JPEG:
  - only the colour channels (RGBA and grey + alpha handled), clamped to 0..1;
  - downscaled to a 1024 px long edge for display;
  - together with the plate's **true** size (`bg_w`, `bg_h`), stashed through `bat_ui_ref`.
- **Known bug to fix in the rewrite.** `bboxes = ""` (possible from an API prompt) raises; it must read as no box.

## 3. The editor (frontend)

A canvas over the background picture, scaled to fit the node.

**Picture**
- The picture comes from, in order:
  - the node's last run (`bg_image`), via the preview cache and the Ctrl+Z replay like the other BAT editors;
  - a file pasted onto the node, dragged onto the canvas, or picked with **Load Image** in the context menu;
  - for SeC and SAM 3.1, the frame of the clip wired upstream (the shared "source preview" helpers).
- When a picture with a true size arrives, `width` / `height` are set to that size, so the coordinate space is always plate pixels.
- **Clear Image** in the context menu removes the picture; points and boxes stay.
- With no picture, the canvas shows a short hint. SeC: "No picture yet / Run once (or connect a clip) to load it, then Shift+click the object".

**Points**
- **Shift + left click:** adds a positive point (green) and starts dragging it.
- **Shift + right click:** adds a negative point (red) and starts dragging it.
- **Left drag on a point:** moves it.
- **Right click on a point:** deletes it.
- Each point shows its index in a small badge beside it, placed so it doesn't cover a neighbour.
- Points are clamped to the picture.
- **A fresh Points Editor starts with one positive point at the centre. SeC starts with none:** SAM2 drops a frame's mask prompt as soon as any point lands on it.

**Box (one)**
- **Ctrl + left drag:** draws the box, in any direction.
- **Drag inside the box:** moves it.
- **Drag a corner or an edge:** resizes it.
- **Right click on the box:** deletes it (`bboxes` back to `[{}]`).
- The cursor shows the action under the mouse (move, the resize directions).
- The box is clamped to the picture.

**Other**
- **Right click on empty canvas:** the context menu (Load Image, Clear Image).
- **"handles" slider (top right):** scales the drawn size and hit radius of point handles, 30–300 %. It is display only, remembered per browser (`localStorage` `bat-pe-handle-scale`), and never changes outputs.
- **Middle-drag:** pans; wheel zooms toward the cursor (display only).
- **Output to widgets.** Every edit writes `coordinates`, `neg_coordinates`, `bboxes`, `points_store`, `bbox_store`. Editing `width` / `height` by hand changes the coordinate space the canvas maps to.

**Lifecycle (BAT conventions)**
- The editor is a DOM widget: the last widget, `serialize: false`, through `addBatDOMWidget`.
- Listeners, timers and observers go through `batTrack`.
- It survives Ctrl+Z and tab switches with its picture (`bat_lifecycle` preview cache and replay), and works in both renderers (Nodes 1.0 / 2.0) and in fullscreen.

## 4. Provenance of the replaced code

All of these were rewritten and then deleted (step 4); none of their code is in the pack.

| File | In the June fork (db2bd4a)? | Treated as |
|---|---|---|
| `bat_points_editor.py` | yes (151 lines) | KJNodes-derived: rewritten |
| `web/bat_points_editor/editor_base.js` | yes (748 lines) | KJNodes-derived: rewritten |
| `web/bat_points_editor/point_editor_canvas.js` | yes (387 lines) | KJNodes-derived: rewritten |
| `web/bat_points_editor/utility.js` | yes (180 lines): `makeUUID`, `chainCallback`, `addMiddleClickPan`, `resolveSourcePreview`, `watchImageInputs`, `captureVideoFrame`, `rectHitTest`, `cursorForBboxMode` | KJNodes-derived: rewritten. Git can't tell which of these BAT wrote at fork time, so all of them are treated as derived. |
| `utility.js` `isVueNodesMode`, `nodeOutputImages` | added later by BAT | BAT's own, no longer needed |

The rewrite builds on BAT's own pieces instead: `addBatDOMWidget` (`bat_node_layout.js`), `batTrack` and the preview cache (`bat_lifecycle.js`), `attachZoomControl` (`bat_zoom_control.js`), `bat_links.js`, `bat_paste_guard.js`. Nothing is copied from the fork or from KJNodes.

## 5. Small UX changes allowed (decision D3)

Allowed, as long as every saved workflow loads unchanged. Each one is listed in the PR that makes it.

Made in the rewrite (step 2):
- **No "Reset canvas" / "Align to image" buttons.** The canvas fits the picture to the node on every resize, and the zoom control's ↺ (or a double-click on its %) resets the view.
- **The fresh node's seed point re-centres** on the first picture's real size if it hasn't been touched (it used to stay at the middle of the default 512 × 512 space).
- **The "handles" slider sits top left** (the fullscreen button owns the top right).
- **An old save's embedded picture** (`imgData`) is shown, then moved into the local preview cache and dropped from the node, so the next save no longer carries it.
- **A click with Ctrl and no drag** draws no box (it used to leave a zero-size box).
