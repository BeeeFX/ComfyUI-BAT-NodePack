# 🦇 ComfyUI-BAT-NodePack

A pack of batch / video utility nodes for ComfyUI. Built around
sliding-context video models (WAN, VACE), generic per-frame batch
manipulation, and a set of interactive on-node canvas editors — crop,
animated crop, grade, and roto — for VFX-style shot work.

These are personal tools that I (BeeeFX) reach for in everyday workflows;
sharing them in case they're useful to others.

---

## Nodes

### Video & batch utilities

| Display name                  | Category       | What it does |
|-------------------------------|----------------|---|
| 🦇 **Video Grid Split**       | `BAT/video`    | Splits a video frame batch into a grid of sub-clips with optional overlap. Useful for tiled rendering where one input video maps to N output regions. |
| 🦇 **Batch Format**           | `BAT/Video`    | Pads an image + mask (+ optional control video) batch to a frame count the target video model accepts — WAN/Hunyuan 4k+1, LTX/Cosmos 8k+1, MiniMax H3 17k+5 — or to a specific count, and returns the padding so 🦇 Batch Crop can trim it back after generation. Replaces *Video Batch Format* and *WAN Batch Frame Format*; old workflows migrate through the popup. |
| 🦇 **Video Loader**           | `BAT/video`    | Standalone video reader. Type a path (with directory autocomplete), then set the range on a dual-handle trim slider with in/out thumbnails. Decodes through the first backend that works — decord, OpenCV, then `torchvision.io` — and emits **IMAGE + MASK + AUDIO + frame_rate**: the mask carries a source's alpha where it has one, and the audio is cut to the same trim window, so a trimmed clip's sound stays in sync without a second node. Decoded ranges are cached in a **byte**-bounded LRU (4 GiB) rather than a 4-entry one — four cached 500-frame 1080p float32 batches is ~50 GB, so an entry count said nothing about memory — which makes the common "re-run with the same trim window" free. The node face reports what the load will actually yield (bit depth, alpha, audio), because whether a `.mov` is 8- or 10-bit and whether it has alpha decides which outputs are worth wiring up and is invisible otherwise. In-node HTML5 preview with a scrubber and frame stepping so artists can verify the range before queuing. |
| 🦇 **Video Combine**          | `BAT/video`    | Encodes an IMAGE batch (+ optional AUDIO) to a video file through ffmpeg. Format catalog in `bat_video_formats/*.json` covers H264 / H265 / VP9 / FFV1 / ProRes / GIF / WebP / EXR-sequence / PNG-sequence. Inline browser player with per-frame stepping, client-side hover thumbnails, save-frame-as-PNG, and smooth playhead via `requestVideoFrameCallback`. **Frame sequences, VFX-style:** a `####` run in `filename_prefix` names the frames themselves (`sh010/comp.####` → `sh010/comp.1001.exr`…, no counter or numbered folder, so a re-render replaces its frames); the first number is the `start_frame` socket (wire 🦇 Loader's `first_frame` to keep a plate's numbering), else 1001. Without `####` a sequence still goes in `<prefix>_NNNNN/` from 1. EXR frames carry `framesPerSecond` (24000/1001 for 23.976), which 🦇 Loader's `fps` 0 reads back. `start_frame` is a socket, not a widget, so saved `widgets_values` are untouched. |
| 🦇 **Framehold**              | `BAT/Utility`  | Selects, reorders or repeats frames of a batch by index: `0`, `0-10` (inclusive), `0, 5, 8-12`, negatives from the end, a descending range reversed; order and repeats are kept. `0` gives a ONE-frame batch. Optional `hold_length` sets the output's length: -1 = the input's (so `5` with -1 is a freeze frame of frame 5 for the whole clip), N = exactly N, holding the last picked frame or cutting the selection. Out-of-range indices clamp; an empty field passes the batch through. Outputs the frames and their `count`. Click the preview strip for a scrubber: ←/→ step, Enter sets the hold, A adds the frame. |

### Loading media

| Display name                  | Category       | What it does |
|-------------------------------|----------------|---|
| 🦇 **Loader**                 | `BAT/Loader`   | One node for anything a comp graph starts from — a still, a `####` frame sequence, a movie, or a folder of images — picked from a single `path` field with directory autocomplete. Multi-layer EXRs come back with their **layers**, **cryptomattes** and header **metadata** alongside the frames; movies reuse 🦇 Video Loader's decode stack, so 10/12-bit ProRes keeps its precision, a real alpha channel lands on `mask`, and `audio` is cut to the loaded range. The layer outputs and the audio are only decoded when something in the graph is actually wired to them, because on a plain plate load nothing reads them and building every layer of a 60-channel comp EXR is the most expensive thing the node can do. The `overscan` widget decides what to do when a render's bounding box is bigger than the format, or moves between frames — see below. Underneath the path field the node says what it resolved to (`EXR sequence · 48 frames · 2048x1080 · 18 layers`), which is how you find out that `###` matched nothing *before* you queue rather than after. For a sequence it also shows the frame range and its holes (`1001–1100 · 3 missing`, in amber); `missing_frames` decides what loading does about them: `warn` (default, as before) loads the frames that exist, `hold` fills each hole with the frame before so the batch keeps the sequence's timing, `error` stops and lists them. `fps` sets a sequence's `frame_rate` (0 = the EXR header's framesPerSecond, else 24), and the `first_frame` output gives the first loaded frame's own number (1001…), or its index for movies and folders. Both widgets and the output are appended last, so saved workflows and their wiring are unchanged. |
| 🦇 **EXR Layer**              | `BAT/Loader`   | Pulls one named layer (`diffuse`, `N`, `depth`, …) out of 🦇 Loader's `layers` output as image + mask. **Pick layer…** lists what the file actually contains, so the name never has to be typed from memory. |
| 🦇 **Cryptomatte Matte**      | `BAT/Loader`   | Turns clicked points into a cryptomatte coverage mask. Wire 🦇 Points Editor (with the loader's `images` as its `bg_image`) into `positive_coords` / `negative_coords`: the IDs under the positive points are kept, the ones under the negative points dropped, and their coverage summed across every rank of the matte. Objects are picked on `pick_frame` (0 by default), so one that enters later in the shot can be selected; or by name from the manifest with `names` (`car*, -car_wheel`, Nuke style), which needs 🦇 Loader's `metadata` wired into `metadata`. |

**🦇 Loader vs 🦇 Video Loader.** They live side by side on purpose. Video
Loader is the one for working *on a movie*: a dual-handle trim slider with
in/out thumbnails and an in-node player, for picking a range by eye. Loader is
the one for everything else, and takes its range the way a sequence does —
skip / every-nth / cap. No existing workflow changes.

**Overscan.** An EXR carries two rectangles: the *display window* (the shot
format) and the *data window* (the bounding box pixels were actually written
for). A render with overscan has a data window bigger than the format; anything
that shrank its bbox has one smaller. Either can change from frame to frame,
and when it does the frames are genuinely different sizes — there is no batch to
build.

- **auto** (default) — load the frames exactly as they sit on disk, but conform
  them to the format when their bounding boxes differ from each other. This can
  only ever *fix* a load that used to fail.
- **crop** — always conform to the format: overscan cropped off, black filled in
  wherever the bounding box falls short.
- **keep** — always load the bounding box as written. A sequence whose box moves
  will error, naming the two frames that disagree.

Conforming applies to every output at once — image, mask, layers, cryptomatte
and the sizes in `metadata`.

A sequence's `metadata` is folded rather than one full header per frame:
`{"frames": N, "common": {…}, "per_frame": [{…}, …]}`, with what every frame
shares (the cryptomatte manifest above all) stored once in `common` and only
what differs (file path, windows, timecode…) per frame. A list of full headers
made a 300 MB string out of a 1 MB manifest on 300 frames. Read it with
`bat_exr.frame_header(metadata, i)`, which rebuilds frame `i`'s full header and
also reads the older list form and a single EXR's plain header.

### Canvas editors

Interactive nodes that draw a live preview on the node itself. All of them
share the display-zoom / pan, teardown, and layout modules described under
[Shared frontend modules](#shared-frontend-modules).

The most involved editors — **Roto**, **Animated Crop**, **Animated Grade**,
**Layered Images**, **HDR Tonal Composite** and **Rescale** — carry a
**⛶ Fullscreen** button in the top-right of their picture area that fills the
ComfyUI window with the editor. It is the *same* editor, moved rather than rebuilt, so
the undo stack, the decoded frames and every setting carry straight across and
edits apply to the node immediately. **Esc** leaves it, unless the editor wanted
that key (Roto's Esc deselects first, and leaves fullscreen on the second
press); the ✕ in the header always works.

**🦇 Video Combine** uses the same overlay, driven from the **⛶** already in its
transport bar (or `F`). It used to call the browser's native video fullscreen,
which promotes the `<video>` element *alone* into the top layer — you got a big
picture and the browser's generic controls, and lost the transport, the scrub
bar and its loop pins, the hover thumbnails, the frame readout, save-frame and
every keyboard shortcut. Maximising the whole player keeps the tool intact and
just makes it big; the timeline and hover thumbs scale up with it. `Esc` clears
the loop pins first if any are set, and leaves fullscreen otherwise.

| Display name                  | Category       | What it does |
|-------------------------------|----------------|---|
| 🦇 **Crop**                   | `BAT/image`    | Crop an IMAGE batch to a rectangular region, dragged directly on the node. Emits the cropped IMAGE + an Uncrop payload (original-size canvas + crop rect) so the inverse op can recompose without state shared through the graph. `constrain_to_canvas` controls whether the box may extend past the frame edge. |
| 🦇 **Animated Crop**          | `BAT/image`    | Keyframed *Crop* — set the box on separate frames and it interpolates between them, for following a subject across a shot. Same `constrain_to_canvas` toggle. |
| 🦇 **Uncrop**                 | `BAT/image`    | Pastes a (possibly resized / generated) IMAGE back at the rect recorded by *Crop*, with optional feather. Handles negative-origin rects from an unconstrained crop. The "inpaint just a region" companion. |
| 🦇 **Grade**                  | `BAT/image`    | Lift / gamma / gain / saturation grade with a live on-node preview — quick look adjustments without round-tripping through another app. **Per channel:** a Master / R / G / B switch under the preview opens one set of sliders (lift, gain, gamma, offset) for the chosen channel, which trims the master (lift and offset add, gain and gamma multiply), plus one saturation for the whole grade (Rec.709 luma). Stored as JSON in the hidden `channel_grade` widget, appended last: an old workflow grades exactly as before. |
| 🦇 **Animated Grade**         | `BAT/image`    | Keyframed *Grade*, for a look that changes across the shot. **Per channel:** the same Master / R / G / B switch as *Grade*, at the bottom of the sidebar; each R/G/B trim and the saturation is a keyframed value (`r_lift` … `b_offset`, `saturation` in the key) that eases like the others. A key without them is identity, so old workflows grade exactly as before. The channel gamma slider is log-scaled (0.25–4, 1.0 in the middle) in both nodes. |
| 🦇 **HDR Tonal Composite**    | `BAT/image`    | Folds an LTX HDR reconstruction (`hdr_linear` from `LTXVHDRDecodePostprocess`) back into the original plate, but only in the tonal extremes — shadows and highlights gain the recovered range and detail while the midtones and the plate's colour stay exactly put. Keyed on tone, not space, so there are no matte edges. Two-stage transfer: level and local contrast move independently, so a clipped sky can gain structure with or without gaining brightness. Because a display has nothing above white, `highlight_headroom` (in stops) buys room for recovered highlights by moving the plate's white down — set it to 0 and the plate's whites come through exactly, at the cost of seeing nothing above them. Two outputs and they live in different worlds: `linear_out` is scene-linear and **unbounded** — whatever range the HDR carried, 50, 200, 1000 — for EXR and Nuke; `image_out` is a Rec.709/sRGB monitoring image in [0,1], because that is what a preview is. Nothing truncates the linear range by default — read it in Nuke as **linear**, not as a Rec.709 display transform (an inverse ODT clamps to [0,1] and will throw the highlights away). `plate_gamma_mode` covers srgb / rec709 / gamma_2_2 / gamma_2_4 / linear and must match how the plate is read in comp — sRGB and Rec.709 differ by up to 65% in the shadows, and the thresholds are keyed in that same encoding so `shadow_start 0.12` means "where this plate reads 0.12". `output_gamma_mode` defaults to `match_plate`, so with no HDR contribution the preview returns the plate untouched. `linear_out_primaries` (rec709 / acescg / aces2065-1) converts the gamut on the way out for ACES pipelines — matrices baked from the ACES primaries and cross-checked against OCIO's built-in config, with `OCIO_CONFIG_PATH` (or `$BAT_OCIO_CONFIG` / `$OCIO`) to derive them from a specific config instead. `hdr_ai` is always taken as scene-linear (which is what LTX's `hdr_linear` always is); the node warns if it peaks below 1.0, the signature of `tonemapped` having been wired by mistake. Memory-conscious on long clips: frames are processed one at a time, HDR sanitisation is per-chunk rather than a resident full-size copy, and outputs nothing downstream reads are not allocated at all (the node reads the prompt to find out). Carries up to 8 optional `hdr_ai_*` inputs behind +/- buttons, each emitting its own image_out/linear_out pair — so several LTX reconstructions of the same plate share one set of settings instead of one copy-pasted node per version. A two-step `Reset to defaults` button (click, then confirm) restores every widget from the node definition itself, so it never drifts from the Python. Live on-node canvas with a viewer exposure and a display transform (auto / OCIO / sRGB / Rec.709 / 2.2 / 2.4 / raw), both display-only — set `preview_ocio_view` and the real view transform is baked from your OCIO config into a 3D LUT so the canvas matches the viewer you actually grade on, which no gamma setting can do, so thresholds can be judged against what is actually above white and on the encode your monitor uses. Runs on ComfyUI's compute device (the GPU when there is one), chunk by chunk, copying each chunk's results back to the inputs' device; out of GPU memory, the whole run is redone on the CPU. |
| 🦇 **Advanced Blend**         | `BAT/image`    | Blends two plates, with optional frequency separation so tone and detail move independently. Nominally a general compositing blend — nine modes (`over` / `add` / `multiply` / `screen` / `overlay` / `soft_light` / `difference` / `min` / `max`), a `mix`, an optional mask — but the case it exists for is folding an upscale back over the original. A SEEDVR2 or similar refiner returns something genuinely more detailed *and* too sharp, and a plain cross-dissolve can't separate those: at 60% you take 60% of the structure along with 60% of the crunch. Splitting each plate at `split_radius` into a low band (tone, colour, large-scale structure) and a high band (edges, texture, grain) unwelds them — `low_mix 1` / `high_mix 0.4` keeps the upscale's resolution and drops most of its sharpening; `low_mix 0` / `high_mix 1` puts *only* A's detail onto B's tone. `soften_a` / `soften_b` Gaussian-blur either plate before any of that (a blur is a lowpass, so this is "take the highs out of A first" with a radius rather than a switch — good for killing an upscaler's grain floor at source). `detail_mode` picks `subtract` (high = x − blur, added back; the classic split) or `divide` (high = x ÷ blur, multiplied back; scale-invariant, so detail transfers into shadows without crushing them and into highlights without blowing them), with `detail_limit` to bound the ratio's fireflies. `detail_gain` scales the mixed band independently of whose detail it is. With separation ON, `blend_mode` applies to the **low** bands only and the high bands are always a lerp — a signed detail band has no meaningful black or white for `multiply`/`screen`/`overlay` to key off. Resolutions never match here, so `resize_mode` (default `match_a`, i.e. B is resampled up to the upscale's size) and `resize_filter` conform them first, and every radius is in working-resolution pixels. The resamplers are implemented in-node rather than borrowed from `comfy.utils.common_upscale`, whose `lanczos` path round-trips through PIL and so clamps to [0,1] and quantises to 8-bit — which would inject quantisation straight into the low band, the one artefact this node exists not to manufacture. **Nothing truncates range**: the resamplers, the Gaussian, the band maths and the `mix` lerp are all unclamped, `clamp_output` is OFF by default, and the `detail` / `difference` outputs are never clamped at all — so a scene-linear or HDR plate passes through with its values above white intact. (`over`/`add`/`min`/`max` are range-agnostic; the other five modes are defined against white = 1.0 and stop meaning what they mean above it.) Three outputs: the blend, the applied high band on 0.5 grey, and signed A−B on 0.5 grey. The node's face is a **plain blend by default**: only `blend_mode` and `mix` are visible, with everything else folded behind a collapsible **Advanced** section that starts closed. That uses the frontend's own advanced-widget mechanism, which both renderers support in 1.49.x but read differently — litegraph checks `widget.advanced`, the Vue renderer checks `widget.options.advanced` — so the node sets both, and litegraph *serialises* `showAdvanced`, so a workflow reopens with the section as you left it. The switch itself is a DOM button at the top of the preview widget, **not** a litegraph widget, and that is load-bearing rather than stylistic: an earlier build used a `serialize = false` button spliced in under `mix`, and although litegraph's `configure()` honours that flag in both directions, **copy/paste did not** — the button consumed `resize_mode`'s slot and every value behind it shifted up one, so `frequency_separation` read `true`, `split_radius` read `NaN`, and the dropdowns went blank. At least one of the several paths that consume `widgets_values` (litegraph `configure`, the Vue `widgetValueStore`, the clipboard deserialiser, `migrateWidgetsValues`, `fallbackWidgetsValuesNames`) ignores it, so the general rule is: **never put a non-serialising widget mid-list.** A DOM widget is immune by construction — `serialize: false` *and* last, so nothing can shift behind it. Nodes saved while that bug was live are repaired on load: the node snapshots its pristine defaults in `onNodeCreated` (which runs before `configure`, so they are the definition's own values, with no table to drift) and resets anything that cannot possibly be legitimate — a non-finite number, or a combo value that is not one of its own options — logging what it touched. A wrong-but-valid value is deliberately left alone. The Python coerces the same way on its side, so a corrupted workflow from any source cannot put a `NaN` into a blur radius. Live on-node canvas with Result / A / B / Detail / Diff views, hold-to-compare-B, zoom/pan with a reset button, a pixel probe, and a hover **?** listing every interaction (hold-to-compare in particular is invisible until someone tells you about it). The preview has **two layers**. The *draft* is the browser re-running the blend on a small lossless tile — instant, so it tracks a slider, and approximate, because its radii are scaled into tile space. The *full* layer is a request to `/bat/advanced_blend/render`, which runs the real `_core` on the real plates at **full resolution** and returns a PNG of exactly the region on screen: at fit that's the whole frame rendered properly and downscaled for transport, zoomed in it's native 1:1 pixels. It is not a mirror of the render — it *is* the render, so it's strictly more correct than the draft even at fit zoom. The trade is latency, not accuracy: the draft carries the drag and the truth lands ~300 ms after you stop. Measured on an A5000, a full 4K frame is ~165 ms and a 1:1 crop ~10 ms. It costs a CPU-side cache of the conformed preview frame between runs (~190 MB for a 4K pair, LRU-capped by `CACHE_MAX_BYTES`), and it needs a re-run if the upstream graph changes. Region renders are asserted **bit-identical** to the same crop of a full-frame render, which is what proves the blur context margin is right — too small a margin is correct in the middle of a region and wrong in a band around its edge, a seam that only shows once you pan. Making the *draft* full-resolution is not an option, and not for want of tuning: the tiles are lossless 16-bit because fine grain is exactly what this node manipulates and exactly what a lossy codec discards first (JPEG at q92–q98 measured destroying 75–105% of the high band's RMS), so the payload is entropy-bound — two full-res 4K tiles would be ~110 MB per execution, and the client-side blend over 8.3 M pixels ~1.8 billion operations. Beyond resolution, three things make it read sharp: the blend composites into an offscreen buffer blitted under a zoom/pan transform (rather than a canvas stretched by `object-fit`, which was most of the old softness), smoothing is off at or above 1:1, and the canvas backing store is sized in device pixels. There is deliberately **no viewer exposure** — range still passes through unclamped, but the display budget goes on detail. The draft blends at **full tile resolution, always**, and for this node that is closer to a correctness requirement than a preference: the preview exists to show what a change does to high-frequency detail, and downscaling destroys precisely that — a smooth quarter-res preview of a sharpening change shows nothing worth seeing. Two earlier attempts traded pixels away (a fixed half-res mip, then a mip chosen adaptively from measured repaint time) and both were wrong in the same way. **The correct degradation for a detail tool is to drop frames, not pixels.** The adaptive version also penalised the common case for nothing: the Gaussians are memoised on their radius, so only `split_radius`, `soften_a` and `soften_b` recompute them — every other slider (`mix`, `low_mix`, `high_mix`, `detail_gain`, `detail_limit`, the modes) is a cheap per-pixel pass over cached blurs and was being downscaled for no reason at all. Dropping frames only works off the main thread, since a 768×432 blend at a wide radius is hundreds of milliseconds of uninterruptible typed-array loop that would freeze the graph and the slider being dragged — so the blend runs in `bat_blend_worker.js`, requests coalesced to the newest, and a slow blend costs latency rather than responsiveness. **Full** also means the canvas never changes quality while you adjust a widget: the full-resolution render already on screen is *held* while its replacement computes, rather than dropping back to the draft, so there is no flicker between two sharpnesses mid-drag. It goes briefly stale instead of briefly soft, and the badge says which. Pan and zoom are the deliberate exception — they move the *region*, so the old render genuinely no longer fits and would be drawn over the wrong part of the picture; there it does fall back to the draft. That exception is the fragile half of the rule, so `shouldHoldFullRender` is extracted and tested rather than left inline. The `drag` dropdown offers Half and Quarter for weak hardware, but nothing selects them automatically. And the server layer used to refuse to help, because pure debouncing meant it only fired once you let go — precisely when you'd stopped needing it. It's now throttled as well as debounced, paced by its own measured round trip, so it refreshes mid-drag when it can keep up; zoomed in, where a 1:1 crop costs ~10 ms, the real render effectively follows your hand. Detail and Diff carry differences of a few code values, so they get an ×1/×4/×16/×64 amplification pivoted at mid grey — inspection only, and offered on those two views alone. `tests/verify_advanced_blend.py` runs the preview's JS through quickjs against the Python and asserts the two agree, so the canvas can't silently drift from the render. | Cancellable mid-run, and outputs nothing downstream reads are not allocated.
| 🦇 **Layered Images**         | `BAT/image`    | Stacks up to 8 images with a per-layer blend mode, opacity and optional mask — what *Advanced Blend* can't do, which is more than two things at once. `image_1` is the bottom; `image_N`/`mask_N` pairs appear as you wire them, one spare always ready, and a gap in the middle just closes rather than leaving a hole. Full W3C/Photoshop mode set (19), including the four **non-separable** colour modes — hue, saturation, colour, luminosity — which reason about the pixel as a colour rather than per channel. Compositing is the real W3C form with accumulated alpha, not a chain of lerps: `co = as(1−ab)Cs + as·ab·B(Cb,Cs) + (1−as)co`. That matters at the bottom of the stack — layer 1 composites over nothing, so its mask makes it genuinely semi-transparent, and the second output is that alpha. An RGBA layer with no mask wired uses its own alpha as its mask, so it composites "over" (a wired mask wins). A lerp chain would have silently baked black into those pixels. Per-layer settings live in a **layers panel** on the node body (mode, a draggable opacity bar from `bat_scrub.js`, visibility, click-a-letter to solo), persisted as JSON in one hidden STRING widget the way *Roto* stores its shapes. Deliberately not per-layer widgets: a widget list that changes shape with the input count is a widget list whose saved values shift, which is exactly what corrupted *Advanced Blend* when its toggle was a widget. The panel lists layers top-first like a compositing app, and the bottom layer's mode is disabled with an explanation, since it has nothing beneath it to blend with. Same two-layer preview as *Advanced Blend* — a draft composited in a worker for instant feedback, the real thing rendered by Python at full resolution over the visible region a moment later — with view buttons that adapt to the stack: Result, A, B, C… one per connected layer, plus Alpha. Range-agnostic, `clamp_output` off by default. Note that `normal`, `plus`, `minus`, `darken` and `lighten` are the only modes that stay meaningful above white; the rest are defined against white = 1.0. |
| 🦇 **Exposure Bracket**       | `BAT/image`    | Splits a plate into N exposures for separate LTX SDR→HDR passes. Exposure is a multiply in linear light, then re-encoded and clamped, so on a scene-linear plate exposing down genuinely reveals what sits above white. Output slots appear and disappear with `count` and are labelled with their EV; `custom_stops` takes a typed list and overrides the generated layout. **Live on-node strip** previews every stop as a thumbnail, with a big view of whichever one is selected. It answers the question the widgets can't: `count`/`spacing`/`direction` describe a bracket in the abstract, but whether it's worth rendering depends on the plate — exposing down something already clipped flat at 1.0 recovers nothing, and eight LTX generations is an expensive way to find that out. Python ships a scene-linear tile with its above-white values intact and the strip re-derives each stop locally, so a plate with real range visibly gains highlight structure as the stops go down and a clipped one visibly doesn't. A `clip` toggle flags red where a stop has hit white and blue where it has hit black, with the percentages under each thumbnail; the usual verdict is "spacing is too wide" or "there's nothing up there". `plate_gamma_mode` repaints live (the tile ships as-received, so the strip applies the decode itself). `preview_frame` picks the frame — appended last in the widget list on purpose, since ComfyUI restores `widgets_values` positionally and inserting anywhere else would shift every saved workflow's values by one. It takes effect on the next Run (which frame is shipped is Python's decision), and the strip says so rather than appearing to ignore you. |
| 🦇 **Exposure Merge**         | `BAT/image`    | Recombines those passes into one linear HDR, weighting each pixel by how well exposed it was in that pass's own input — so each region comes from the pass that saw it best, and overlapping passes average out LTX's per-pass hallucination. Auto-aligns the passes by measuring their real ratio where they overlap, rather than trusting that LTX preserved the input exposure. Input slots track the connected *Exposure Bracket*: change its `count` and the merge grows or shrinks to match, each slot labelled with the EV it expects. It resolves the bracket through Reroutes, falls back to growing one spare slot at a time when nothing is connected, and never trims a slot that has a live link. **Live on-node canvas** re-runs the merge locally from per-pass tiles, so `align` / `reference` / `well_exposed_sigma` can be judged rather than guessed. The viewer exposure is essential rather than decorative here: the output is unbounded linear, so at 0 EV you are only looking at its [0,1] slice, and "did the highlights merge sensibly" is a question about what sits above that. A **Weights** view false-colours each pass and tints every pixel by the mix contributing to it — a region in one flat colour came from one pass alone (raise `well_exposed_sigma` if you wanted averaging there), and a near-black region means every pass was badly exposed and the merge is running on its weight floor. Per-pass **solo** buttons show each pass scaled by its own alignment factor, which is how you tell a levelling problem from a weighting one, and a pixel probe reads the merged value plus each pass's weight and percentage contribution. The alignment factors the render actually measured are shipped down to the canvas and used while the widgets still match them; once you move a slider it recomputes from the tile and labels the number an estimate, because `auto` measures over the whole frame and a tile is a few hundredths of the pixels. |
| 🦇 **Rescale**                | `BAT/image`    | Changes resolution, with a live preview that **does not change size on screen**, for judging how far a plate can come down before an upscale starts to suffer. Modes `factor`, `long_edge`, `short_edge`, `width`, `height`, `megapixels`, `match_reference`; `multiple_of` snaps both axes. Five unclamped float resamplers; `clamp_output` is off by default. Outputs the image plus `width`, `height` and the applied `scale`. Viewer: Fit / 1:1 / 2:1 / 4:1, a wipe against the source, hold **B** for the source, an RMS / PSNR readout. How the viewer works and why: [Rescale: the viewer](#rescale-the-viewer). The batch resamples on ComfyUI's compute device (the GPU when there is one) in chunks, with Cancel and a progress bar between them; a chunk that runs out of GPU memory finishes on the CPU. A 4-channel (RGBA) batch is resampled **premultiplied**, so a lanczos edge doesn't drag a transparent pixel's colour into the opaque side, and alpha stays in [0,1]. **Sizing:** a `box` mode (box_width × box_height, `box_fit` fit / fill / pad: fill centre-crops to the box, pad centres on black with the mask 0 on the border); `never_upscale` holds any mode at the source size; `pixel_aspect` desqueezes anamorphic plates (2.0 for 2×; every mode then sizes the desqueezed frame and the output has square pixels). The widgets a mode doesn't read are hidden (still saved). All are appended after `ringing` with the old behaviour as defaults, and the viewer repairs a stray value an old save hands them. The viewer shows the resample; for fill / pad its size readout adds where it lands (`→ crop 1920×1080`). **Viewer looks** (display only, rendered in float before the screen's 8-bit copy): `diff` shows |rescaled − original| ×8 on the rescaled side (black = the round trip lost nothing), and the `EV` slider (−6..+6) exposes both sides, so a scene-linear plate's superwhites can be brought into view. The readout's RMS / dB stay on the real values. |
| 🦇 **Roto**                   | `BAT/image`    | Draw and animate bezier roto shapes on the node; outputs a MASK. |

### Masks

| Display name                  | Category       | What it does |
|-------------------------------|----------------|---|
| 🦇 **Grow Mask**              | `BAT/mask`     | Dilates a MASK by N pixels. |
| 🦇 **Erode Mask**             | `BAT/mask`     | Erodes a MASK by N pixels. |
| 🦇 **Matte Temporal Smooth**  | `BAT/mask`     | Takes the frame-to-frame flicker out of a matte from a per-frame keyer or matting model (CorridorKey 2 off a non-screen plate, MEMatte, SAM). Each pixel of the alpha — and of the optional foreground, with the same weights so colour stays in step — is averaged with its ±`radius` neighbours, weighted by `exp(-M / motion_tolerance)` where M is how much the **plate** changed near that pixel: still edges get smoothed, moving ones are left alone. M compares all three channels after a 5×5 blur (grain is not motion), then a 5×5 max-filter spreads the strongest nearby change onto each pixel — the blur alone dilutes the motion signal exactly at a moving edge and left a trail. Never luma: on the shot it was built for, skin and an orange wall have the same luminance and a luma gate dragged the moving hand's edge (0.52 vs 0.21 worst change). Measured there (83 f, 1920×1318, CorridorKey 2 output): one-frame blink pixels 326 → 37 per frame, alpha jitter 3.3 → 2.1, semi-transparent edge pixels kept. Lower `motion_tolerance` trails less and smooths less (0.02: 59 blinks, 0.14 worst edge change). `plate_colourspace = linear` encodes a scene-linear plate before comparing so the tolerance means the same thing. Rolling 2r+1-frame window on the GPU, so memory doesn't grow with clip length; nothing is clamped (HDR foreground survives). Without a foreground wired, the `foreground` output is the plate unchanged. |
| 🦇 **Despill**                | `BAT/mask`     | Despills a keyed **straight** foreground and reviews the key, from any keyer (CorridorKey 2, MEMatte, …). Classic average despill — spill = G − (R+B)/2, clamped at 0, taken out of G and given half each to R and B; mirrored for blue — blended by `despill_strength`. Optional `method`: `average` (that, the default), `limit_to_max` (gentle: the screen channel capped at the brighter of the other two) or `limit_to_min` (strong: at the darker); optional `luminance_restore` adds the Rec.709 luminance the despill took out back as neutral grey (0 = off). One alpha frame can serve the whole clip. Outputs the despilled straight `foreground`, `premultiplied` (foreground × alpha), a `comp` over checker / black / grey / white, composited in linear light (IEC sRGB, sign-mirrored so scene-linear negatives survive), and a `spill_map` MASK (spill removed × strength, built only when wired). Built for CorridorKey 2, where despill is a widget on the key node and changing it re-keys the whole clip: set the key node's despill to 0 and put this after it, and only this node re-runs. `ComfyUI-BAT-CorridorKey2/tests/test_bat_despill_parity.py` checks the pixels are the key node's — despill bit-identical, checker comp within 6e-8 of its preview — while everything here is BAT's own MIT code. **Why the straight foreground looks soft on its own:** it is meant to be multiplied by alpha; where alpha is near zero keyers carry the subject's colour on past the edge (10–20 px of hair colour on the test shot) and nothing pins it frame to frame, so judge and render from `premultiplied` or `comp`. The on-node **viewer** is server-rendered by the same `render_view` that makes the outputs, over the visible region only, so it cannot drift and zoomed in shows real pixels: Comp / Alpha / FG / Premult / Spill (removed, ×4) / Plate, despill slider + green/blue + background written straight into the widgets, hold **B** for no despill, wheel zoom at the cursor, drag pan, Fit / 1:1, ←/→ frames, ⛶ fullscreen. A fitted 1920×1318 view is 25–45 ms (GPU while ComfyUI is idle, CPU ~100 ms while a job runs so a running key is never pushed out of VRAM), a 1:1 crop ~20 ms. Frames travel as raw RGB — PNG encoding was 84 of every ~100 ms — and are reached through **weak** references to ComfyUI's own cache of the inputs, so the viewer costs no memory and says so when ComfyUI frees them. Rendering a zoomed-out view by shrinking first and despilling after was tried and rejected: despill is non-linear, and it came out up to 88/255 wrong on the spill view. |
| 🦇 **Merge Mattes**          | `BAT/mask`     | Combines a **primary** matte with a **secondary** one without the problems of add or max. Built for CorridorKey 2 (primary) + MEMatte (secondary): the primary is better overall, the secondary sometimes holds extra hair strands just outside its edge or is solid where the primary has holes, and the primary also finds subject the secondary missed. `merged = max(primary, secondary × zone × strength)`, where the trust **zone** is the primary's subject (`> threshold`) closed by `fill_holes` px — so holes and narrow gaps count as inside — then extended with a linear falloff to 0 at `edge_reach` px. So: never below the primary, never brighter than either matte (no add/screen over-brightening), the secondary is ignored beyond `edge_reach`, and a gap is only filled where the secondary also sees subject (closing over a real gap between arm and body changes nothing unless the secondary claims it too). Optional **cleanup** (off by default) is the one way the secondary can lower the matte: it fades primary pixels that are semi-transparent (< 0.9), where the secondary says clear background, beyond `cleanup_distance` px from the secondary's subject — for a primary's haze over a wall. Off by default because per pixel that haze and real hair wisps only the primary found look the same: measured on the shot it was built for, cleanup from 6 px cleared most of a chin-gap ghost and ~9 % of the hair-wisp alpha; from 16 px it kept 99 % of the wisps and only thinned the ghost. Outputs `merged`, `added`, `removed` and `trust_zone` for checking. On that shot (83 frames, 1920×1318) the merge flickers less than either input: one-frame blink pixels 273/frame vs 326 (CorridorKey 2) and 463 (MEMatte). |

### Segmentation

| Display name                  | Category           | What it does |
|-------------------------------|--------------------|---|
| 🦇 **SAM 3.1 Segmenter**      | `BAT/Segmentation` | Click or describe an object, watch the mask follow your hand, track it through the clip. Runs on ComfyUI core's own SAM 3 / 3.1 (`comfy/ldm/sam3`) — nothing vendored, nothing pip-installed — with `sam3.1_multiplex_fp16.safetensors` in `models/checkpoints` ([Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1), Meta SAM Licence: commercial use allowed, military / weapons / ITAR uses prohibited). **Click mode**: click = object, right-click = not object, drag = box; each edit re-segments the annotation frame in ~20 ms once the frame is encoded (~120–330 ms the first time), because the server keeps the frame's backbone output and only re-runs the decoder. **Text mode**: type `person` (or `person, dog`) and every match appears numbered on the frame within ~0.5 s; click one to keep or drop it. `detect_new_objects` keeps looking for the prompt while tracking, so people who walk in later join the mask — dropped matches are tracked too, invisibly, precisely so re-detection can't re-add them. One mask out per node: the clicked object, or every kept match merged. Tracks both ways from `frame_index_select` (core only goes forwards from frame 0); the backward pass runs on a reversed *view* (`_ReversedFrames`: core's tracker only reads `.shape`/`.device`/`.dtype` and one-frame slices) and writes straight into the output, so no copy of the clip is made (was +2.8 GB on a 3 GB clip, now +0.6 GB; masks bit-identical). The run registry caps its bit-packed masks at 768 MB, newest run always kept. The viewport has a scrubber (`bat_scrub.js`'s frame timeline: grab anywhere on the bar, the drag holds when the pointer leaves it, and only one frame load runs at a time while you drag); after a run, or **▶ Track**, it shows the tracked mask on every frame. ▶ Track queues a trimmed prompt — the node, its upstream, and the internal `Bat_Sam31TrackSink` output node — as a normal job, so ComfyUI's cache hands the result to the next full queue run instead of tracking twice. The run's `ui` carries a token, never pixels: frames come from `/bat/sam31/frame` on demand, from a **weak** reference to the upstream batch, so nothing image-sized lands in ComfyUI's history. Live routes return 409 while any job executes (the executor owns the GPU). Text detections deliberately skip core's per-instance crop refine: 13× the time (2.9 s vs 0.19 s for 11 people) for IoU 0.976–0.999 against unrefined. Optional **🦇 SAM 3.1 Advanced Params** (model, direction, threshold, max objects, detect interval, frame limit, click refine passes). Measured against SeC on the same 1080p clip (A5000): identical inside a shot (IoU 0.97–0.99), 6× faster load, 2.3 GB vs 8.7 GB VRAM — but across hard edit cuts SeC re-finds the object and SAM 3.1 loses it, so 🦇 SeC Segmenter stays for cut-heavy material. Built for Nodes 1.0 and 2.0 via `addBatDOMWidget`. |
| 🦇 **SeC Segmenter**          | `BAT/Segmentation` | SeC video object segmentation with the points editor built in: one node instead of SeC's loader + segmentation + a separate points editor. Shift+click = object, Shift+right-click = not object, Ctrl+drag = box, on the frame picked by `frame_index_select`; tracks both ways from there. Slower than 🦇 SAM 3.1, but its MLLM re-grounds the object after hard edit cuts, so it stays the choice for cut-heavy material. Runs under ComfyUI's model management (`auto_unload_model`). Frames are written for tracking at a long edge of at most 1024 px (SAM 2 works at 1024 anyway) and the masks come back at the clip's size; the backward pass keeps only the frames near the current one plus the MLLM's memory frames, and checks for cuts against the frame processed just before. The model (`SeC-4B-fp16.safetensors`, ~7.35 GB, `models/sams/`) never downloads by itself; with `auto_download` on it comes from a pinned revision and is checked against its sha256. Vendored SeC + SAM 2 code, Apache 2.0 (`bat_sec/NOTICE.md`). |
| 🦇 **SeC Advanced Params**    | `BAT/Segmentation` | Optional settings for 🦇 SeC Segmenter, wired into its `advanced` input: model file, device, flash attention, mask overlap, tracking direction (default bidirectional), object id, max frames to track, MLLM memory size, offload video to CPU, `auto_download` (off by default). Without it the segmenter uses the defaults in `bat_sec_advanced.DEFAULTS`. |

### VACE

| Display name                  | Category       | What it does |
|-------------------------------|----------------|---|
| 🦇 **VACE Batch Tool**        | `BAT/vace`     | Batch builder for VACE (Video Authoring Compositor) workflows. Composes per-frame image / mask / control inputs into a single stacked batch with optional fill colour and premultiplication. Adds `+ Keyframe` / `− Keyframe` buttons to the node for variable-length input editing. |

### WAN sliding-context

| Display name                  | Category       | What it does |
|-------------------------------|----------------|---|
| 🦇 **WAN Context Calculator** | `BAT/wan`      | Recommends optimal `num_frames` / `context_frames` / `stride` / `overlap` for the WAN sliding-context video model based on your input clip and target priorities (quality vs. speed). |
| 🦇 **WAN Batch Format**       | `BAT/wan`      | Formats an input image batch into the WAN sliding-context structure. Pads / trims to target frame count, applies static-standard window timing, and emits a debug-window visualisation. |
| 🦇 **WAN Batch Crop**         | `BAT/wan`      | The inverse of *WAN Batch Format* — crops a WAN-formatted batch back to its original frame count after generation, removing the start/end padding. |
| 🦇 **Wan Reference Aligner**  | `BAT/wan`      | Aligns a reference image / batch to a WAN-formatted target. Handles the per-frame indexing math so a still ref (or short ref clip) broadcasts onto the same window layout as the target, ready to feed into a control branch. Debug overlay on the node visualises the detected window layout. |

### Editor & I/O helpers

| Display name                  | Category       | What it does |
|-------------------------------|----------------|---|
| 🦇 **Points Editor**          | `BAT/editors`  | In-node 2D points editor with image backdrop, point labels, multiple colour groups, and JSON serialisation. Used upstream of any node that wants explicit (x, y) point sets — typically ControlNet OpenPose / face-region nudging / per-region prompt masks. A box with no points is a valid prompt (SAM takes it); only an empty canvas stops the run. |
| 🦇 **Frame Picker**           | `BAT/editors`  | Contact-sheet grid of every frame in a video *or* a `####` frame sequence, with filesystem autocomplete on the path. Click a cell to pick it; only that one frame is decoded at full resolution, so scrubbing a heavy EXR sequence stays cheap. The grid is virtual (only the rows in view exist, thumbnails load when scrolling pauses), so a 20k-frame sequence is as light as a short one; thumbnails are cached server-side (48 MB LRU, keyed by the file's mtime + size). Cells show the file's own frame number (1001…), the bar shows the range and how many frames are missing; `frame_index` stays an index from 0, so saved workflows pick the same frame. |
| 🦇 **Filename Prefix**        | `BAT/io`       | Builds output filename prefixes from workflow context, for consistent naming across a render. |

### Workflow / graph tools

| Display name                  | Category       | What it does |
|-------------------------------|----------------|---|
| 🦇 **Bypass Switch**          | `BAT/workflow` | Named toggles that bypass / un-bypass saved selections of nodes, subgraphs and backdrops. Not wired into anything — it has no inputs, no outputs and never executes; it *manages* the graph rather than being part of it. For handing someone a template they can drive without knowing which twelve nodes to Ctrl+B. |

#### Bypass Switch

Drop one on the canvas. It starts empty, with a single **＋ Add first toggle…**
button.

1. Press it. The canvas goes into **selection mode** — a banner appears at the
   top of the screen and the current selection is cleared.
2. Click / shift-click / rubber-band whatever belongs together: nodes, subgraph
   nodes, backdrops.
3. Press <kbd>Enter</kbd> to confirm (<kbd>Esc</kbd> cancels and restores what
   you had selected). Name it, optionally drop it into an exclusive group.

You get a toggle on the node body. Clicking it sets every node in that
selection to **Always** (mode 0) or **Bypass** (mode 4). **✎ Edit toggles…**
opens a dialog to rename, reorder (▲▼), regroup, re-select and delete.

The behaviour that is worth knowing before you build a template on it:

- **Toggles are independent by default.** Put several in the same *exclusive
  group* and they draw as one dropdown — `Mode: Video` — where only one can be
  on. Better on a canvas widget than fake radio buttons, and the mutual
  exclusion is visible rather than something you find out by clicking.
- **A backdrop is remembered as a backdrop.** The nodes a toggle controls are
  whatever is inside that backdrop *at the moment you click it*, so anything
  you drag in later is covered with no re-capture. Loose nodes are remembered
  by id.
- **Opening a workflow rebuilds the toggles but does not touch node modes.**
  The bypass state is already in the workflow JSON, so re-asserting it would be
  redundant at best — and at worst it would silently undo hand-bypassing done
  on purpose. Right-click ▸ **Re-apply all toggles to the graph** when you do
  want the switch to be authoritative.
- **On is unconditional.** A toggle switched on forces mode 0, including on a
  node someone had muted. A toggle that sometimes left a node switched off
  would not be worth having in a template.
- **Deleting a toggle leaves its nodes alone.** It removes the switch, not the
  bypass.
- **Missing and duplicated targets are flagged.** A toggle whose targets were
  deleted draws a ⚠ and the edit dialog offers a one-click clean-up. Ids are
  *not* remapped on paste, so copying the switch together with its targets
  gives you a copy that still drives the originals — that case is detected (two
  switches sharing preset ids can only be a copy) and the newer node is marked
  and warned about. Re-select its toggles.

State lives in one hidden JSON `presets` widget, so it saves into the workflow,
survives undo/redo (which in ComfyUI is a full graph reload, and so only keeps
what actually serialises), and is readable in the `.json` if a template ever
needs hand-repair.

All nodes register under `class_type` keys prefixed `Bat_…`, e.g.
`Bat_WanBatchFormat`. Display names start with 🦇 so they're easy to spot
in the *Add Node* menu.

---

### Utility, logic & conversion

Small nodes for the plumbing between the big ones — displaying a value,
converting a type, picking a branch. They exist so a graph doesn't need a
general-purpose third-party pack installed just to turn a number into a
padded string.

**Check core first.** ComfyUI now ships `PrimitiveString` / `Int` / `Float` /
`Boolean`, `ComfyMathExpression`, `ComfyNumberConvert` ("Convert Number",
which takes INT/FLOAT/STRING/BOOL and emits FLOAT and INT), `ComfySwitchNode`
(If/Else), the `String*` / `Regex*` family and `PreviewAny`. Everything below
is something core does *not* cover — nothing here duplicates a core node.

| Display name                 | Category      | What it does |
|------------------------------|---------------|---|
| 🦇 **Show Any**              | `BAT/Logic`   | Prints any value on the node face **and passes it through unchanged**, so it can sit inline on a wire — core's `PreviewAny` outputs the *rendering* of its input, not the input, so it cannot. Tensors are summarised (`Tensor(48x1080x1920x3) float32 cuda:0`) rather than dumped, also inside a dict such as a LATENT. Never errors when there is nothing to show; see *Parked and empty readouts* below. |
| 🦇 **Show Tensor Shape**     | `BAT/Logic`   | Shape, layout (`batch 48 · 1920x1080 · 3 ch`), dtype, device, value range, mean and memory size — recursing into lists and dicts, so 🦇 Loader's `layers` output can be inspected in one node. Passes the value through and also emits the report as a STRING. Same empty-value and parking behaviour as Show Any. |
| 🦇 **Convert Any**           | `BAT/Convert` | any → STRING / INT / FLOAT / BOOLEAN, picked on the node. Handles the cases `int()` and `bool()` get wrong: `"3.7"` → `3`, and `"false"` / `"0"` / `"no"` → `False` (plain `bool("False")` is `True`). Numpy numbers and one-element tensors are read as their value. |
| 🦇 **Any to String**         | `BAT/Convert` | Renders any value as text — `auto` (readable summary), `json`, or `repr` for debugging exact types. Tensors are summarised by shape and range rather than dumped, so a frame batch can't flood the graph. |
| 🦇 **Number to String**      | `BAT/Convert` | Formats a number as text with zero-padding, fixed precision and affixes: `42` → `0042`, `3` → `v003`, `3.14159` → `3.14`. Padding applies to the integer part only, and a negative keeps its sign outside the zeros (`-0007`). This is the frame-number / version-string node. |
| 🦇 **Compare**               | `BAT/Logic`   | Two values and an operator → BOOLEAN, for driving a switch off a frame count or a resolution. Core only compares strings. Twelve operators, including the four zero-comparisons (`a > 0`, `a <= 0`, `b > 0`, `b <= 0`) carried over so migrated nodes keep their setting. |
| 🦇 **Index Switch**          | `BAT/Logic`   | Pass through one of **ten** inputs, chosen by an integer. Core's switch is binary, so choosing between five loaders otherwise takes four chained If/Else nodes. The inputs are **lazy**: the branches you didn't select are never executed, not executed-and-discarded. |
| 🦇 **List Length**           | `BAT/Logic`   | Item count of a batch, list or string. An image batch reports its frame count; a LATENT its number of samples. |
| 🦇 **List Index**            | `BAT/Logic`   | Item N of a batch or list; negative counts from the end. An image batch **keeps its batch dimension**, so the result is still a valid IMAGE; a LATENT stays a LATENT (with that sample's `noise_mask` / `batch_index`). |
| 🦇 **List Batch**            | `BAT/Logic`   | Joins two batches, lists or LATENTs. Image batches concatenate along frames and must agree on resolution and channel count — mismatches name both shapes rather than failing deep inside torch. |

**Parked and empty readouts.** A display node has to be an `OUTPUT_NODE`,
or a dead-end readout would never execute at all. But output nodes are
*unconditional execution roots*: the executor adds every one to the run, so a
branch feeding only a readout can never be skipped. Leave eight debug readouts
in a production template and eight branches are pinned into every queue.

To park one, **bypass it (Ctrl+B)**. A bypassed node is left out of the prompt,
so it pins nothing, and it still passes its value through. Until December 2026
an `enabled` toggle did this through laziness (`check_lazy_status` only asked
for `value` while on), but artists didn't understand it and it output `None`
while off. It is gone; retro-compat has two layers:

- saved graphs: `web/bat_show.js` patches `configure()` so a readout saved
  *off* loads **bypassed**; the stale `enabled` value and widget socket are
  dropped, and the `value` link is re-pointed from slot 1 to slot 0;
- API prompts (Nuke Bridge, Templates, farm jobs) still post `enabled`, which
  ComfyUI drops because the node no longer declares it. `bat_show.py` reads it
  back from the hidden `PROMPT`, and a legacy `enabled: false` still skips the
  upstream branch. That is why `value` stays lazy.

**Nothing to show is a sentence, never an error.** An unwired input is never
requested (requesting an absent input raises `NodeInputError` in the executor
and fails the whole queue; that was the production bug fixed on 23 Sep in
`5198def`). The backend prints `nothing to show`, `None`, `(empty list)` and so
on, and tags each run with `bat_show_state`. For the "no value arrived" case,
the frontend replaces the text with the reason it can see in the graph: input
not connected, source muted, source bypassed with nothing to pass, or an
empty subgraph input. **Bypass trap:** for an any-type input, the frontend
replaces a bypassed source with whatever that node was fed *in the same slot,
whatever its type* (`_getBypassSlotIndex`: `"*"` → same index), so bypassing
a VAE Decode shows the latent. The panel flags this with a ⚠ line.

The panel draws at most 20 000 characters, and **Copy** copies the full text.
The backend caps what it sends at 200 000 (`MAX_TEXT`), because every run's `ui`
payload sits in the history in memory. When the upstream sends a ComfyUI list,
each run is labelled `[0]`, `[1]`…

## Rescale: the viewer

Changes resolution, with a live preview that **does not change size on screen**. Built for one specific judgement: how far a plate can come down before an upscale starts to suffer. An upscale done on a smaller, perfectly sharp source beats one done on a bigger, slightly soft source, so the useful move is to scale down to just before detail loss becomes visible — and nothing in ComfyUI answers that, because every other preview scales *with* the image, so halving the resolution just makes the picture on the node smaller and tells you nothing about the pixels. This viewer inverts that: the picture is held at a constant size in your eye and only its resolution changes underneath, so pulling `scale` down shows detail going away rather than a thumbnail shrinking. Structurally, not by convention — the screen box is computed from the zoom and the node's size and nothing else, so no widget on the node can move it.

Sizing modes: `factor`, `long_edge`, `short_edge`, `width`, `height`, `megapixels`, and `match_reference` (the only one that may change the aspect ratio); `multiple_of` snaps both axes for models that insist on 8 / 16 / 64, which is also the only thing that can shift the ratio by a fraction of a percent. Five unclamped float resamplers (`lanczos` / `bicubic` / `bilinear` / `area` / `nearest`), all of which widen the kernel when minifying so none of them alias — an aliasing preview would lie in the direction of "you lost more than you did". `clamp_output` is OFF by default, so a scene-linear plate keeps its values above white and a lanczos undershoot below black survives for you to look at. Outputs the image plus its `width`, `height` and applied `scale`, so a downstream upscaler can be driven from the number you settled on.

The viewer is region-based: `Fit` / `1:1` / `2:1` / `4:1`, wheel zoom, drag to pan, ←/→ to step `preview_frame`, a draggable **wipe** against the unscaled source, and hold **B** to see the source at any time. `magnify` picks how the rescaled region gets back to screen size and is a viewer control rather than a widget because it is a display decision: `pixels` (nearest, the default) puts one output pixel in one visible block, so you are looking at the real pixel grid rather than at a resampler's opinion of it — which is the thing actually being decided — while `smooth` (lanczos) is the round-trip test of *information*, original versus round trip at the same size, where what looks missing is what the downscale genuinely threw away.

The wipe divider carries a grip you can aim at, and both the grip and its grab zone come from one function, in canvas device pixels, with the grab zone specified in *displayed* pixels so it stays the same size under your finger at any graph zoom. That is not fussiness: the first version converted pointer events with `devicePixelRatio` alone, which is exactly right at graph zoom 100% and progressively offset either side of it — litegraph scales the node with a CSS transform that `clientWidth` knows nothing about — so the handle had to be aimed *next* to rather than *at*, by up to 100 px at 50% zoom, and at far-out zooms could not be hit at all. `tests/verify_rescale.py` now asserts a click on the drawn divider hits it at every graph zoom, and that the old conversion misses wherever it drifted further than the tolerance, so the bug cannot come back quietly. The wipe is also kept a few percent off either edge, because flush to one the handle is half outside the panel and there is nothing left to grab — and, being persisted, a workflow reopened in that state came back unusable; the extremes are what the compare button's `scaled` / `original` modes are for, one click away.

The status bar warns when the graph is not at 100%, because a "1:1" view scaled by the canvas is 0.7 screen pixels per source pixel and a sharpness judgement made on it is optimistic. The readout carries an RMS and a PSNR of that round trip over the visible region, because "noticeable" is a judgement and a number is a useful second opinion (the eye tends to go before ~48 dB on grain and long after it on flat CG).

Two layers, as in *Advanced Blend*: a **draft** that is this file scaling the tile it already has via two `drawImage` calls, and the **truth**, a POST to `/bat/rescale/render` that runs the node's own resampler on the cached frame at full resolution. Both halves of the comparison come back as **one** stacked PNG, which is what makes the wipe trustworthy rather than a transport micro-optimisation: they are framed from one snapped region on the server, so they cannot disagree by a subpixel and show a step at the divider that reads as detail — and the wipe then costs nothing, because it never leaves the browser. PNG, never JPEG: the subject is per-pixel sharpness and a DCT codec would put its own texture exactly where we are looking. Region renders are asserted **bit-identical** to the same crop of a full-frame resize, which is what proves the kernel context margins are right.

Every request is stamped with the state it was made for and a response is only applied if that state is still current, which is what makes frame stepping behave: a render in flight when the frame changes used to be painted anyway when it landed, and only *then* was the new frame requested, so stepping showed each previous frame flash up before the one you asked for. A response is evidence about a moment, and the moment can be gone by the time it arrives. A view change holds it too, and **re-projects** it: the render knows which source rectangle it covers and the view knows which one it is showing, so one linear map draws the pixels it already has in their true new position, the way a map stretches its old tiles while new ones load. Dropping them instead was a real bug rather than a rough edge — what remained to fall back to was the whole-frame thumbnail, which is a picture of the frame *Python* shipped, so after moving `preview_frame` every zoom or pan put the OLD frame back on screen. The thumbnail is now only used when it is a picture of the frame being asked for; otherwise the panel says `Loading frame 6…` rather than showing frame 0 with nothing to say it is the wrong one. A wrong frame is worse than no picture. The badge names all three kinds of not-the-truth separately, because each means something different about what you are looking at: the wrong frame (`frame 3 → 6…`), the right frame in the wrong place (`view draft`), or the right frame in the right place at an out-of-date scale (`stale`). Changing frames also deliberately **holds** the picture on screen rather than dropping back to the draft — the draft is the whole-frame thumbnail of the frame *Python* shipped, so falling back to it flashed the anchor frame, a different picture entirely; holding means the framing stays put and only the content updates, the way a video scrubber behaves, with the badge naming which frame the pixels actually are while the new one is in flight.

The cache holds one CPU-side frame per node (~99 MB for 4K, LRU-capped) plus a **weak** reference to the whole input batch: while the upstream output is still in ComfyUI's own execution cache the viewer can scrub to any frame at full resolution with no re-run and no extra memory, and when it has been freed (`--cache-none`, a graph edit) the frame stepper marks the number with an asterisk instead of pretending — "this is frame 40" is exactly the claim you are relying on when you pick a frame to judge on.

## Video formats

*Video Combine* reads its encoder presets from JSON files in
`bat_video_formats/` — drop a new file in there to add a format, no Python
changes needed. Alongside the ffmpeg arguments, each preset can declare:

| Key | Meaning |
|---|---|
| `video_args` / `audio_args` | ffmpeg arguments, with `{widget}` placeholders |
| `widgets` | Widgets exposed on the node. Each supports `label` (friendly name) and `hidden`. |
| `derived` | Compute one widget from another. ProRes uses this so `pix_fmt` follows `profile` — picking 4444 automatically selects an alpha-capable pixel format instead of leaving it to the user. |
| `requires_even_dims` | Pad odd width/height, required by h264 / h265 / ProRes. |
| `metadata` | Metadata writer to use (e.g. `ffmpeg_mov`), so the workflow can be recovered from the written file. |
| `input_color_depth` | Request 16-bit input for formats that benefit, e.g. ProRes and EXR. |
| `browser_playable` | Whether the inline review player can play the result directly. |

---

## Profiler

A sidebar panel (bat icon → **BAT Profiler**) that instruments *every* node in
the graph — not just this pack's — and answers the two questions you ask when a
workflow misbehaves: **which node ate the memory** and **which node ate the
clock**.

Per node it records wall time, RSS delta and peak, VRAM delta and peak, payload
bytes in and out, and disk I/O. Rank the list by any of those, click a row to
select and centre that node on the canvas. Above the list, RAM and VRAM are
charted live against the machine's real ceilings — a fixed ceiling rather than
an auto-scaled axis, so "how much headroom did I actually have" is readable at a
glance.

**It is off until you switch it on**, and the switch is per browser, not per
server. This is one shared process; an artist who never opens the panel runs the
original code path, because the arming gate sits at the top of `execute_async`
and their prompts never enter the instrumented branch. Your choice is
remembered, so a browser that was recording before a crash comes back recording.

**History is per workflow.** Runs are bucketed by workflow path, so five open
tabs each see only their own profiles — the analysis of a WAN render never
appears in an unrelated comp graph. Records are written to `localStorage` as
they stream in rather than at run end, which is the point: the backend's history
dies with the process, so after an OOM kill you reload the page and the last
node to complete is still sitting at the top of the list.

### Reading the charts

RAM and VRAM are plotted against the machine's **real ceiling** rather than
auto-scaled to the data — auto-scaling makes every run look equally alarming,
while a fixed ceiling shows at a glance how much headroom there actually was.
The ceiling itself is drawn as a dashed red line, since it is the one you die at.

To make a chart that small actually readable:

- **Horizontal gridlines land on round numbers**, computed in the unit the label
  is written in, so a 125 GB axis gets lines at 25/50/75/100 GB rather than at
  some exact fraction that renders as "34.36 GB".
- **A left gutter holds the value labels**, so they never sit on top of the curve.
- **A dashed "start" line** marks where memory sat before the run began —
  without it you cannot tell how much of the height this run is responsible for
  and how much was already there when you pressed Run.
- **Vertical gridlines** fall on round durations, capped at five divisions
  because the labels collide past that at sidebar width.
- **Hovering** gives a crosshair and an exact readout — elapsed time, both
  series, and the node that was running at that instant. At this size the grid
  tells you roughly where you are; the readout tells you exactly.

Clicking the figure in a chart's header (`122 GB peak / 125 GB`) switches that
axis between the ceiling and a fitted range. Ceiling is right almost always, but
a 288 MB trace on a 24 GB axis is a flat line pinned to the floor — true, and
useless — and fitting it is the only way to see its shape. A fitted axis is
labelled `· fitted` so the reading is never ambiguous.

### Copy report

**Copy report** puts a few KB of plain text on the clipboard, meant to be pasted
straight into a chat or a ticket. It carries the machine's ceilings, the memory
trajectory, which nodes peaked, which nodes kept memory, and — after a crash —
which node was running when the process died.

That last one is the reason the button exists. **An OOM kill leaves no error
behind**: the kernel SIGKILLs the process, nothing is raised, no
`execution_error` is sent, the websocket just stops. So the report can never be
produced by the thing that died. It is reconstructed afterwards in the browser
from records that were streamed to `localStorage` before the lights went out,
and three details make it diagnostic rather than a data dump:

- **It names the node that was running, not the last one that finished.** The
  culprit never completes, so it has no record of its own. The panel tracks it
  separately from core's `executing` event; the last one with no matching
  completion is the suspect.
- **A run left at `running` that neither the page nor the backend considers live
  is relabelled `lost`** — that state *is* the OOM signature, and it is what
  lets the report state a verdict.
- **Every figure is against its ceiling.** "18 GB VRAM" means nothing without
  "of 24 GB".

Peak and held get separate tables on purpose: one node peaking high and twenty
nodes each keeping half a gigabyte are different bugs with opposite fixes.

If `navigator.clipboard` is unavailable — which is the norm, since it needs a
secure context and ComfyUI is usually reached over plain `http://` on a LAN
address — it falls back to a hidden textarea, and then to showing the text for
manual selection.

### What the numbers mean

| Column | Meaning |
|---|---|
| **Time** | Wall time inside the node. |
| **VRAM peak** | High-water allocator VRAM while the node ran — the number that decides whether you OOM. Exact, via `max_memory_allocated`. |
| **VRAM held** | Still allocated *after* the node returned. Positive values accumulate down the graph and are why a long workflow dies twenty nodes later. |
| **RAM peak** | High-water process RSS. Sampled at 5 Hz, so a spike that opens and closes inside 200 ms can be missed — deltas are exact, peaks are observed. |
| **Data in / out** | Bytes of tensor payload crossing the node. |
| **Disk I/O** | Syscall-level (`read_chars`/`write_chars`). Block-layer counters under-report badly on NFS, which is where the plates live. |

Cached and skipped nodes are listed but excluded from ranking by default.
ComfyUI does not merely short-circuit a cached node — `ExecutionList` never adds
it, so `execute()` is never called for it; those rows are reconstructed at run
end by diffing the prompt against what was actually visited.

### Where it hooks

Two module-level functions in `execution.py` are rebound, both called as globals
from inside `PromptExecutor` — no source patching, no subclassing:

- **`execute()`** — the per-node boundary.
- **`get_output_data()`** — the single normal-path producer of a node's outputs.
  Measuring payload here rather than reading `caches.outputs` back means the
  profiler never touches the output cache, so it cannot perturb LRU recency or
  the RAM-pressure cache provider. It also hands over `input_data_all` for free.

A `ProgressHandler` would have been the official extension point (ETC_Farm uses
one), but it never sees a node's payloads, which is half of what the panel is
for.

### Caveats worth knowing

- **CUDA is asynchronous.** Without a sync at each node boundary, GPU work is
  billed to whichever later node happens to block. *GPU sync* (on by default)
  makes attribution correct; it moves where work is billed rather than adding
  work.
- **Peak VRAM needs a counter reset** per node. That counter is process-global,
  but nothing in ComfyUI core reads it, so resetting is safe.
- **Async and lazy nodes re-enter `execute()`.** Records accumulate: time sums,
  peaks take a max, deltas span first entry to last exit. For a genuinely async
  node the wall time is not the work's duration, and the row says so.

### Cost

Measured on a 29-node graph of deliberately trivial nodes, so the fixed cost is
visible rather than lost in noise:

```
unarmed            179.9 ms
armed              201.1 ms      +0.73 ms per node
  of which GPU sync              +0.24 ms per node
  probes + payload               +0.74 ms per node
```

Read it as a **per-node constant of roughly 1 ms**, not as the +12% that
benchmark implies. On a real graph, where a node takes tenths of a second to
minutes, it disappears. An unarmed client pays nothing measurable — one identity
check per node.

---

## Canvas zoom

ComfyUI stops you zooming out at 10%, which on a large comp graph is not far
enough to see the whole thing. `web/bat_canvas_zoom.js` lowers that floor —
default **5%**, i.e. twice as far out, adjustable down to 1% under
*Settings → 🦇 BAT → Canvas*.

There is one number behind every zoom gesture in the frontend:
`canvas.ds.min_scale`, which litegraph's `DragAndScale.changeScale()` clamps
against. The wheel, Alt+`-`, the View menu's *Zoom Out*, the zoom-percentage
box and the two-finger pinch all end up there, so moving that one field covers
all of them. Zooming *in* is untouched — `max_scale` stays at litegraph's 10×.

Far out, core's own level-of-detail rendering draws nodes as plain boxes and
the DOM-widget layer stops laying out widgets too small to read. That is the
point of an overview, and it is also why the extra range stays cheap: more
graph area costs box fills, not text and HTML.

> Not to be confused with `bat_zoom_control.js` below, which is the
> display-only zoom *inside* a node's preview canvas. This one is the graph.

---

## Run selected output nodes

`Alt`+`Enter` queues **only the selected output nodes** and the nodes feeding
them, instead of the whole graph. Rebindable under *Settings → Keybinding*,
and mirrored read-only under *Settings → 🦇 BAT → Hotkeys* so it is findable
from where the rest of the pack's options live.

The execution half of this is not ours. The frontend has shipped the command
since 1.19.6 — `Comfy.QueueSelectedOutputNodes`, which is what the ▶ button in
the selection toolbox and the node menu's *Run branch* both call. It resolves
the execution path of the selected output nodes and queues the prompt with
`partialExecutionTargets`, which reaches the server as
`partial_execution_targets` on `/prompt` and becomes the output set in
`execution.validate_prompt()`. What core does *not* ship is a keybinding for
it: the default list binds `Ctrl`+`Enter` to *Queue Prompt*, `Ctrl`+`Shift`+
`Enter` to *Queue Prompt (Front)* and `Ctrl`+`Alt`+`Enter` to *Interrupt*, and
leaves the branch command registered but unbound — mouse-only. That gap is
what `web/bat_hotkeys.js` fills.

It fills it with a *default* keybinding (`registerExtension({ keybindings })`)
rather than a `keydown` listener of our own, which is what makes it
configurable for free: core's capture dialog owns rebinding, unsetting,
conflict warnings and per-user persistence, and core's `keybindHandler` owns
the bailouts — no firing while a dialog is open, no firing from a text field
for combos that are text-reserved. A hand-rolled listener would have to
reimplement all of that, slightly differently.

`Alt`+`Enter` is the one free member of the Enter family, which puts "queue
this branch" next to its siblings rather than somewhere unrelated. It carries
a modifier, so like `Ctrl`+`Enter` it still fires from inside a text widget.

The BAT row is deliberately **read-only**. The combo lives in core's keybinding
store; a second editable copy in the BAT panel would be a second source of
truth that could disagree with it. It reads the effective binding back out of
`Comfy.Keybinding.NewBindings` / `UnsetBindings` — the public settings that
`persistUserKeybindings()` writes that store into — so it shows the shipped
default, the user's combo after a rebind, or *Not bound* once cleared.

With no output node selected you get core's own "please select output nodes"
toast. Guessing at the output nodes downstream of the selection, or falling
back to a full queue, both risk rendering something nobody looked at.

---

## Memory and Cancel

Long batches are where nodes run out of RAM or ignore Cancel, so the pack
follows a few rules (applied pack-wide in December 2026, each one checked
bit-identical against the previous output):

- **Allocate outputs once and fill them.** Building per-frame lists and
  `torch.stack` / `torch.cat`-ing them holds the clip twice at the end
  (Despill, Uncrop animated, Animated Grade). Blend only where a mask is
  non-zero, in place on the output copy (Uncrop: was ~5x the plate). Divide /
  premultiply in place or a few frames at a time (Grid Merge, VACE Batch Tool).
- **Poll Cancel and report progress per frame or chunk:**
  `bat_interrupt.check()` and `bat_interrupt.progress(total).update(k)` (both
  no-ops outside ComfyUI). Despill, Roto, Uncrop animated, Animated Grade, and
  before them Advanced Blend.
- **Skip outputs nothing reads.** `bat_prompt_hooks` stamps each pruning
  node's inputs with what is wired, so the cache stays correct; new nodes
  read it with `output_wanted(prompt, slot)` and declare only the hidden
  `PROMPT`, never `UNIQUE_ID` (that puts the node id in the cache key, so a
  paste re-runs the node and everything after it). Crop / Animated Crop
  `rect_mask`, Batch Format's grey `control_video`, the SeC / SAM 3.1 `preview`
  overlay, Merge Mattes' debug outputs and Despill's `premultiplied` / `comp`
  are 1x1 stubs when unwired. SAM 3.1's ▶ Track sink reads `preview` exactly
  when the full graph does, so its trimmed prompt and the next full queue share
  one cache key.
- **Thumbnail strips** for the canvas editors (Roto, Animated Crop, Animated
  Grade) come from `bat_strip.preview_strip`: shrunk on torch, encoded on a few
  threads, and reused while the input batch is the same tensor (an edit no
  longer re-encodes 240 JPEGs).
- **Cryptomatte ranks** are read as (id, coverage) channel-pair views; the split
  fourth channel is paired with its `*_alpha` instead of concatenated.

## Shared frontend modules

These modules under `web/` are shared by the canvas editors rather than
duplicated per node:

- **`bat_clip_source.js`** — where a node's IMAGE batch comes from: walks
  upstream to a file-backed loader and maps a batch index to the file frame
  through each loader's trim maths. Shared by the SeC and SAM 3.1 segmenters;
  `tests/verify_sec_frame_bounds.py` checks the maths against the loaders.
  When none of that reaches a picture (an unknown loader, a VRI, a generated
  batch, a subgraph input), both get one from a run with no prompt: SAM 3.1
  returns an empty mask with the clip's token, and SeC sends its preview strip
  to the editor (a hand-sent "executed" message) and then stops with "No usable
  prompt", before it loads the model.
- **`bat_zoom_control.js`** — display-only zoom + pan for the on-node
  preview, so you can pull back and work on a crop or roto that extends past
  the frame edge. Purely a view transform; the backend only ever sees widget
  values, never this. Carries an explicit **reset-view** button (the percentage
  readout and a double-click on the image have always reset too, but neither
  announces itself), and marks its canvas for `bat_paste_guard.js` — a
  middle-drag to pan is the gesture most likely to trigger the X11 paste bug
  described there. `state.imgW` / `state.imgH` are part of its contract, not
  optional: `zoomTo()` reads them to anchor zoom-toward-cursor, and a host that
  leaves them unset gets a wheel that drifts the image instead of zooming into
  the point under the pointer. *Advanced Blend* also uses it for the opposite reason —
  to go past 1:1 and inspect real pixels — which works because it composites
  into an offscreen buffer and blits that under the transform, rather than
  letting CSS scale a canvas. Note the module's contract is in **CSS** pixels:
  it anchors zoom-toward-cursor by reading back `state.dispScale/offX/offY`, so
  a host that computes those in device pixels will zoom toward the wrong point
  on any HiDPI display.
- **`bat_scrub.js`** — a draggable value bar, to replace `<input type="range">`
  in the on-node panels. A native range is poor in a narrow column for three
  reasons: only the ~12px thumb is grabbable, there is no pointer capture so the
  drag dies the moment you slide out of a cramped row, and resolution is however
  wide the control happens to be (100 steps through 40 px is 2.5% per pixel).
  This makes the whole bar the target, captures the pointer for the gesture, and
  adds shift-drag for fine adjustment so precision is not bounded by width —
  plus double-click to reset, wheel to step, and arrows when focused. All its
  arithmetic is normalised against `getBoundingClientRect()`, which makes it
  immune to the graph zoom; Nodes 1.0 CSS-transforms DOM widgets by the canvas
  scale, so a control working in raw pixels would drift as you zoom. Nine files
  in the pack still use a native range and would all benefit.
  `makeFrameTimeline` is the same pattern shaped as a clip's frame bar (a 22 px
  hit area round a thin track, a fill and a playhead), taken from the ML Farm
  hub's preview player, which dropped a native range for the same reasons.
  Frame f owns [f/n, (f+1)/n) of the bar and is read with `floor()`: `round()`
  reads the right half of each cell as the next frame, so the head ran ahead
  of the hand. While the bar is held, `set()` from outside is ignored, so a
  slow preview catching up cannot pull the head back. Used by the SAM 3.1
  Segmenter.
- **`bat_blend_modes.js`** (with `bat_blend_modes.py`) — the W3C/Photoshop blend
  modes, separable and non-separable, as the single source for both sides. Two
  things in there look like mistakes and are not: the non-separable four use luma
  weights 0.3/0.59/0.11 (the spec's, and Photoshop's — *not* Rec.709, which the
  HDR nodes correctly use for a different job), and `clipColor` writes its
  corrections as `l + (c − l) * k` with `k` forced to 0 on a neutral colour.
  That second one is load-bearing: the spec divides by a span that goes to zero
  as a colour approaches neutral, and guarding that denominator with an epsilon
  amplifies a 1e-8 spread into a ~1e-2 error — the preview and the render
  disagreed by 0.16 on such a pixel before it was written this way.
- **`bat_layered_core.js`** / **`bat_layered_worker.js`** — the layered composite,
  DOM-free and off the main thread, on the same pattern as the blend worker.
- **`bat_blend_core.js`** — the Advanced Blend maths with no DOM and no ComfyUI:
  the blend modes, the reflect-padded Gaussian, the radius-keyed blur cache, the
  band split and the view→RGBA painter. Extracted so three consumers share one
  implementation — the editor (as a fallback), the blend worker (where it
  normally runs), and `tests/verify_advanced_blend.py`, which used to work by
  slicing the top off the editor file and now just imports it.
- **`bat_blend_worker.js`** — that core, off the main thread. Tiles are copied in
  once per execution; each repaint posts params and gets back a transferred RGBA
  buffer, so the per-frame cost back to the main thread is a pointer rather than
  1.3 MB. The float buffers the pixel probe needs only come back on a settled
  frame, since shipping 8 MB per frame to service a hover would cost more than
  the blend. Entirely optional: if the worker cannot be constructed the editor
  blends synchronously instead — slower, stuttery at wide radii, but correct.
- **`bat_paste_guard.js`** — one page-wide guard against a Linux-only bug. On
  X11 the middle mouse button pastes the PRIMARY selection, which the browser
  delivers as a `paste` event on the *document*, which ComfyUI answers by
  pasting your clipboard nodes — so a middle-click inside any on-node HTML
  editor dropped a copy of them on the graph. Litegraph's own canvas is safe
  (`processMouseDown` calls `preventDefault`), which is exactly why **DOM
  widgets were the hole**: a pointerdown that lands on one never reaches that
  handler. It cannot be fixed locally either — the paste comes from the
  selection machinery, not from our event, and arrives at the document rather
  than at our element — so the guard is a capture-phase document listener
  (capture beats ComfyUI's bubble-phase handler), armed only for 400 ms around a
  middle press or release inside a marked element, and installed once per page
  rather than once per node. Coverage is automatic: `addBatDOMWidget()` marks
  everything that goes through it, so all thirteen editors that use it are
  covered along with any written later. The points editor calls `addDOMWidget`
  directly and marks itself. *Filename Prefix* is deliberately **not** marked —
  it is a text editor, and middle-click paste into a text field is a real X11
  feature someone may actually want.
- **`bat_lifecycle.js`** — `onRemoved` teardown for editor resources
  (playback intervals, `ResizeObserver`s, `IntersectionObserver`s, RAF loops,
  window-level pointer listeners). Without it, deleting a node left all of
  that running against a detached DOM indefinitely.
- **`bat_node_layout.js`** — dual-mode DOM-widget sizing, so the editors lay
  out correctly under both ComfyUI Nodes 1.0 (litegraph canvas, sized from
  `node.size`) and Nodes 2.0 (`Comfy.VueNodes.Enabled`, which computes height
  bottom-up from each widget's `computeLayoutSize()`).
- **`bat_transfer.js`** — the display transfer functions (sRGB / BT.709 /
  gamma 2.2 / 2.4 / linear, both directions) as exact mirrors of the ones in
  `bat_hdr_tonal_composite.py`, which is where the authoritative versions live.
  Any preview showing what an exposure or a grade will look like has to run the
  same curve the render will. Two asymmetries in there look like bugs and are
  not: `linear` decodes as the identity but *encodes* through sRGB (linear has
  no display encoding of its own to offer), and the forward curves are not
  clamped to 1 on the way out. Used by *Exposure Bracket* and *Exposure Merge*;
  *HDR Tonal Composite* predates it and still carries its own copies.
- **`bat_hdr_preview.js`** (with `bat_hdr_preview.py`) — high-precision
  preview transport. The usual 8-bit JPEG thumbnail makes a 16-bit render and
  an 8-bit one arrive byte-identical, and clamps away anything above white
  entirely; this ships a small zlib'd 16-bit tile alongside it so the
  preview maths runs on the source's real values. The tile is log2-encoded
  (format 2) between its own min and max, so one code is the same fraction of
  a stop at any level: a linear spacing (format 1, still decoded for cached
  payloads) left the shadows next to a 200 firefly a handful of codes, and
  the canvases showed banded or black shadows the render did not have.
  Used by *Grade*,
  *Animated Grade*, *HDR Tonal Composite*, *Advanced Blend*, *Exposure Bracket*
  and *Exposure Merge*. Several of those could not have a meaningful preview at
  all without it, since their whole subject is values a JPEG cannot represent —
  the bracket strip in particular exists to show whether there is anything above
  white to recover, and a clamped source answers that wrongly, always
  cheerfully, in the direction of "yes there is".

---

## Tests

`tests/` holds equivalence checks for the nodes whose live preview is a second
implementation of the render. Those nodes carry an implicit promise — that what
the artist dials in on the node body is what Run will produce — and two
hand-written implementations of the same algorithm drift the first time someone
edits one side. So the tests run both and diff them.

There is no Node.js on the render machines, but the `quickjs` wheel embeds a
full ES2020 engine in-process, which is enough: the numeric half of each
extension is pure, DOM-free, and can be sliced out of the file and evaluated
directly (sliced, not copied — a copy would drift exactly the way the test
exists to prevent).

```bash
pip install quickjs

# Live preview == render (the JS slice against the Python)
python tests/verify_advanced_blend.py
python tests/verify_exposure_bracket.py     # also: the OCIO config lookup
python tests/verify_layered_images.py
python tests/verify_rescale.py
python tests/verify_web_modules_parse.py    # every web/**/*.js compiles as an ES module
python tests/verify_easing.py               # editor curves, JS vs Python
python tests/verify_lines_web.py            # 🦇 Lines' JS vs its Python
python tests/verify_pose_web.py             # 🦇 Pose's JS vs its Python, viewer wiring
python tests/verify_sam31_web.py

# Nodes
python tests/verify_loader.py               # every kind of thing 🦇 Loader reads
python tests/verify_frame_picker_grid.py    # 🦇 Frame Picker's virtual contact sheet
python tests/verify_video_loader.py
python tests/verify_video_combine_inputs.py
python tests/verify_video_combine_migration.py   # Stable-era workflows load with the right values
python tests/verify_video_combine_trc.py    # preview routes on ffmpeg 7 and 9
python tests/verify_hdr_tonal_gpu.py        # 🦇 HDR Tonal Composite on the GPU (parity when CUDA is there)
python tests/verify_hdr_preview_tile.py     # HDR preview tiles: shadows survive a firefly, old tiles still decode
python tests/verify_video_combine_sequences.py   # #### prefixes, start_frame, EXR fps
python tests/verify_crop_grade.py
python tests/verify_animated_crop.py
python tests/verify_crop_wysiwyg.py        # rotated crops: editor box == render, no Uncrop seam
python tests/verify_roto.py
python tests/verify_channels_and_masks.py   # the IMAGE / MASK shapes other packs emit
python tests/verify_grid_merge.py
python tests/verify_mask_morph.py
python tests/verify_despill.py
python tests/verify_output_pruning_table.py   # every skipped output is in the prompt-hooks cache table
python tests/verify_merge_mattes.py [PRIMARY_NPZ SECONDARY_NPZ]
python tests/verify_matte_temporal_smooth.py [PLATE_DIR ALPHA_NPZ]
python tests/verify_lines.py                # CPU, no weights
python tests/verify_lines_models.py         # needs BAT_LINES_MODELS (skips without)
python tests/verify_pose.py                 # one real CPU inference per model
python tests/verify_utility_nodes.py        # also: the migrations (see below)
python tests/verify_filename_prefix.py      # every rule that refuses a segment instead of rewriting it
python tests/verify_edge_inputs.py          # empty batches, LATENTs in the list nodes, numpy numbers, box-only prompts

# Segmentation
python tests/verify_sec_frame_bounds.py
python tests/verify_sec_frame_cache.py      # backward-pass frame cache stays small
python tests/verify_sec_model_management.py # SeC under ComfyUI's model management, previews out of history
python tests/verify_sam31_track.py          # tracking ranges vs the old implementation, stub net, CPU
python tests/verify_seg_outputs.py          # outputs nothing reads are not built
python tests/verify_sam31_backend.py [FRAMES_DIR]   # GPU + the SAM 3.1 checkpoint

# Shared machinery and frontend
python tests/verify_js_hygiene.py           # silent JS traps; no input.link / output.links / selected_nodes reads
python tests/verify_prompt_hooks.py         # output pruning vs ComfyUI's output cache
python tests/verify_ram_cancel.py           # Cancel per frame, in-place blends, strip reuse, pruned outputs
python tests/verify_preview_routes.py       # preview encoding off the event loop
python tests/verify_ui_ref.py               # the preview-payload sidecar
python tests/verify_cache_budget.py         # the thumbnails' localStorage budget
python tests/verify_path_widget.py
python tests/verify_bypass_switch.py
python tests/verify_canvas_zoom.py
python tests/verify_hotkeys.py
python tests/verify_fullscreen.py
python tests/verify_profiler.py
```

CI (`.github/workflows/tests.yml`) runs every `tests/verify_*.py` on CPU
against ComfyUI v0.45.0, the version the studio ships, which must pass, and
against master, which is informational.

`verify_utility_nodes.py` is the odd one out: the utility nodes have no live
preview to diff, so what it guards is the *migration*. Those mappings rewrite
someone's workflow in place, and a wrong widget index or output slot changes
what the graph computes without any visible error — so it checks the cases
that would be silent, chiefly that `StringToInt` lands on `ComfyNumberConvert`'s
INT output rather than its FLOAT one, that every one of `easy compare`'s
operators still exists here, and that the display nodes never request an
unwired input. `verify_show_any.py` covers the display nodes' empty-value
sentences, the legacy `enabled` retro-compat (saved graphs and API prompts),
the size caps and the panel's reasons, list labels and Copy text.

The profiler is verified in two layers. `verify_profiler.py` covers the pieces
in isolation — the payload walker (including that it retains no references to
what it walks, since a profiler that pins output tensors would cause the OOM it
diagnoses), the arming gate, record accumulation across re-entries, the CUDA
probes, and that the `execution.py` signatures it reads positionally are still
the ones upstream ships. `verify_profiler_e2e.py` drives a real server through a
real prompt, which is the only thing that proves the hooks actually fire:

```bash
./env/bin/python main.py --port 8791 --listen 127.0.0.1 &
python tests/verify_profiler_e2e.py
python tests/bench_profiler.py      # overhead, armed vs unarmed
```

`verify_advanced_blend.py` covers 43 parameter combinations across both detail
modes, every blend mode, masked and unmasked, SDR and HDR input. Tolerance is
1e-4 absolute; the observed worst case is ~1e-5, which is float32 noise (Python
accumulates the Gaussian in float32, JS in float64).

`verify_layered_images.py` covers all 19 blend modes over a grid that includes
every value the formulas branch on plus values outside [0,1], then 304 composite
configurations (19 modes × depths 1/2/3/5 × masked/opacity/disabled variants),
the alpha output, region independence, and `parse_layers` against malformed
state. Its tolerance is **depth-scaled**, which is a measurement rather than a
convenience: Python accumulates in float32 and JS in float64, so error compounds
per layer — 0, 3.7e-6, 1.6e-5, 1.1e-4, 1.75e-4 at depths 1/2/3/5/8, affecting one
pixel in 391. A single layer is required to be near-exact, and that is the
assertion carrying the weight: it proves the nineteen formulas are identical,
because a real difference shows at depth 1 as a residual orders of magnitude
larger. Writing this test first caught two genuine bugs in the Python before any
UI existed — a `ClipColor` that applied both corrections from the original colour
instead of sequentially, and the epsilon amplification described above.

`verify_exposure_bracket.py` covers the transfer functions in both directions
across all five gamma modes, `exposeToSdr` over a range of stops on input well
above white, and the merge's weighting, alignment and accumulation over 216
configurations (every `align` mode, both `reference` modes, several sigmas, 1–5
passes). Its tolerance is **relative**, which matters: a scene-linear plate
decoded through the sRGB curve reaches 1.5e6 on that test's inputs, where
float32's own epsilon is 0.18, so an absolute bound fails on arithmetic that is
perfectly correct. Both sides agree to ~1e-7 relative on the transfer functions
and ~2e-5 on the merge — the latter being float32 accumulation divided by a
weight total that legitimately gets down to 0.03.

Both scripts also evaluate their whole extension with the imports stubbed and
drive `beforeRegisterNodeDef`, so a syntax error or stale identifier in the
editor half fails here rather than showing up as a blank node in the browser.

`verify_bypass_switch.py` is the odd one out: *Bypass Switch* has no render to
compare a preview against — the Python is a stub and the whole node is graph
manipulation. What it tests instead is the manipulation, because every failure
mode there is silent and destructive to somebody's template. The extension is
evaluated whole against a stubbed canvas, DOM and graph, and driven the way the
browser drives it: that the state normaliser is *total* (the preset JSON gets
hand-edited and carried between machines, and a throw inside `configure()`
takes the whole graph load down with it); that a backdrop resolves live, so a
node dragged into it later is covered; that deleted targets are skipped rather
than fatal; that exclusive-group siblings are switched off *before* the winner
is switched on, which is what decides whether a node both of them control ends
up enabled or bypassed; that the widget order follows the preset order with a
group drawing once at its first member; that opening a workflow does not
rewrite node modes; and that a rebuilt widget takes the new state instead of
the value the frontend's store is still holding under that name. The stub store
reproduces that last defect deliberately — it is the one that fires on every
Ctrl+Z.

`verify_rescale.py` covers three claims that are load-bearing enough to be
worth evidence rather than an argument. That a **region render is the render** —
asking the preview endpoint for a rectangle of destination pixels returns
exactly what cropping that rectangle out of a full-frame resize would, over
every filter, minifying and enlarging, at the frame edges and in the middle. Get
the kernel's context margin wrong and the result is correct in the interior and
wrong in a band around it, a seam that only appears once you pan, on the very
tool you are using to judge sharpness. That this module's resampler **is** the
pack's resampler, by diffing whole frames against `bat_advanced_blend._resize`.
And that the size readout is the size rendered, by driving `planSize()` in
quickjs against `plan_size()` over 5675 cases — including the rounding edges,
which is why both sides spell the rounding out as `floor(x + 0.5)` rather than
using their language's default (Python's `round()` is banker's rounding and JS's
`Math.round` is not, so a factor landing exactly on .5 would disagree between
the readout and the file that renders it). Box and nearest come out at exactly
zero; the interpolating kernels sit at ~2.5e-5, which is float32 matmul noise
between two different matrix shapes.

That test also documents one deliberate divergence from *Advanced Blend*: its
`area` box is closed on both sides (`|x| < 0.5`), so an output centre landing
exactly on an input pixel boundary — every third sample of a 2:3 resize, so
480→720 hits it constantly — zeroes both taps and falls through to a nearest
fallback whose rounding is not shift-invariant. *Rescale*'s box is half-open,
which removes the case rather than papering over it. The divergence is
**asserted** rather than skipped, so if that node is ever fixed the test says so
instead of quietly passing. (It is a live, if minor, latent bug in Advanced
Blend's `area` resize_filter when it is enlarging a plate; left alone rather
than changed under a node this one does not own.)

`verify_loader.py` is the odd one out in the other direction: *🦇 Loader* has no
second implementation to diff against, so it is checked against the **bytes on
disk** instead. Every branch is built into a temp directory and read back with
an independent reader — Pillow for the stills, OpenImageIO for the EXRs — and
compared for exact equality, because a loader that returns subtly wrong pixels
poisons every node downstream while looking perfectly healthy. Three claims in
it are worth naming. **Frame order**: EXR frames decode on a thread pool and
land out of order, so each frame is written with a different value and the batch
is asserted to carry them ascending. **Layer aliasing**: the `cryptomatte`
output must *share* its tensors with `layers` rather than duplicate them, which
on a 2K comp EXR is the difference between ~390 MB and ~780 MB a frame and is
invisible unless something asserts it. And **overscan**, over a sequence whose
bounding box genuinely moves frame to frame, in all three modes.

`verify_fullscreen.py` proves the maximise button gives the editor back
unharmed. It reproduces frontend 1.49.6's own `mountElementIfVisible` verbatim
and calls it while the editor is maximised, because the frontend re-appending
`widget.element` into its wrapper on every visibility change is the one thing
that breaks this — and it breaks it minutes later, in another node, as "my roto
editor went blank". It also asserts the root returns to the exact slot it left
carrying a byte-identical inline style string, and that a forced re-measure
(which *Layered Images* triggers whenever its layer stack changes) cannot stamp
the node's design height back onto a full-screen editor.

One thing the exposure test deliberately does not assert: `align="auto"`
measures the ratio between two passes over the whole frame in the render and
over a 256px tile in the preview, so those two cannot agree by construction.
The test drives both sides with the same buffer to isolate the arithmetic, which
is the part that can drift. The tile-vs-frame gap is why the render's real
alignment factors are shipped down to the canvas, and why the canvas labels the
number an estimate as soon as a widget makes it recompute.

---

## Install

### Manual

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/BeeeFX/ComfyUI-BAT-NodePack.git
```

Restart ComfyUI. The nodes appear under `BAT/video`, `BAT/vace`, `BAT/wan`,
`BAT/image`, `BAT/mask`, `BAT/io`, and `BAT/editors` in the right-click
*Add Node* menu.

### ComfyUI-Manager

Not yet listed in the official registry. PRs welcome.

### Dependencies

No extra Python packages — uses `torch`, `PIL`, `numpy`, and
`imageio_ffmpeg` (already in ComfyUI's env). The Video Combine node
shells out to `ffmpeg` for encoding; if `imageio_ffmpeg.get_ffmpeg_exe()`
isn't usable on your box, the node falls back to whichever `ffmpeg` is
on `$PATH`.

Both ffmpeg 7 (imageio-ffmpeg 0.6) and ffmpeg 9 (imageio-ffmpeg 0.8, which
ComfyUI 0.45-era environments ship) are supported. ffmpeg 9 removed two
options the preview routes used to pass, so the pack no longer relies on
either:

- `-vsync 0` is now `-fps_mode passthrough` (frame grab, save frame and
  hover-scrub thumbnails).
- The OpenEXR decoder's `-apply_trc` (the sRGB / Rec.709 views of an EXR
  sequence preview) is now a `lutrgb` filter carrying the same curve. Both
  ffmpeg versions give bit-identical output, within 0.0003 of the exact
  curve. `tests/verify_video_combine_trc.py` checks the curve and the three
  routes end to end against whichever ffmpeg it finds.

🦇 Frame Picker reads EXR through OpenImageIO, like 🦇 Loader. The OpenCV 5
wheels are built without OpenEXR, so `cv2.imread` returns nothing for an
`.exr` there. Without OpenImageIO the picker falls back to OpenCV, then
imageio, and logs that the frame has been clipped to 8 bits.

---

## Workflow compatibility

These nodes were previously published internally under an `ETC_Tools`
pack with `Volt_*` class names. If you have old workflows that reference
those legacy class names, the BAT pack ships a frontend shim
(`web/bat-migrations.js`) that registers the `Volt_* → Bat_*` mapping
with a separate ETC suite migration tool. Without that companion tool
installed the shim no-ops silently; you'd need to drop the new BAT nodes
in by hand.

A migration is only registered when its legacy node type is **not installed**
in that ComfyUI. The migration tool offers every registered migration it finds
in a graph, working node or not, so with `comfyui_controlnet_aux` installed
beside BAT every workflow using Canny, LineArt or DWPose asked to "replace"
nodes that ran fine, on every open. The check runs in the extension's `setup`
hook, after the frontend has registered the node types and before the first
workflow loads; the browser console lists the migrations it left out. Remove
the old pack and the offer appears.

For fresh installs (the vast majority of public users) none of this
matters — just install and add nodes as usual.


### Migrating off ComfyUI-Easy-Use, comfyui-art-venture and ComfyUI_QwenVL

Both packs `pip install` into the running venv at node-execution time, which
silently rewrites a shared environment mid-job; easy-use before v1.4.1 also
writes files to any path from `easy saveText`. Workflows that use their
utility nodes are handled by the usual migration popup — open the workflow and
accept the replacement.

Where **core ComfyUI** covers the node, the popup points at the core class
rather than a BAT one, because the cheapest node to maintain is the one
nobody has to maintain:

| Legacy node | Replaced by | Note |
|---|---|---|
| `easy showAnything` | 🦇 Show Any | |
| `easy showTensorShape` | 🦇 Show Tensor Shape | |
| `easy convertAnything` | 🦇 Convert Any | |
| `easy compare` | 🦇 Compare | all ten operators preserved |
| `easy lengthAnything` / `indexAnything` / `batchAnything` | 🦇 List Length / Index / Batch | |
| `easy anythingIndexSwitch` | 🦇 Index Switch | ten branches, matching the old index range |
| `StringToInt` | `ComfyNumberConvert` (core) | the output link moves to the INT slot |
| `StringToNumber` | `ComfyNumberConvert` (core) | |
| `easy string` / `int` / `float` / `boolean`, `BooleanPrimitive` | `PrimitiveString` / `Int` / `Float` / `Boolean` (core) | |
| `Qwen2.5VL` (alexcong) | `AILab_QwenVL_Advanced` (1038lab) | 9 widgets → 16; see below |

**The QwenVL consolidation.** Two packs implemented the same model and both
ended up in studio workflows. The one kept is **1038lab's ComfyUI-QwenVL**,
because its `video` input is a piped IMAGE batch — alexcong's takes a
`video_path` string, a file that must already be on disk, so video can never
come from a Loader or a VAE decode inside the graph.

The migration targets the **Advanced** node, the only one of the pair carrying
`temperature`, `max_tokens` and `seed`. Three things make it more than a
rename:

- **The prompt.** 1038lab splits it into `preset_prompt` (a dropdown) and
  `custom_prompt` (free text), and `custom_prompt` wins outright when non-empty
  (`AILab_QwenVL.py:368-370`). alexcong's single `text` therefore goes into
  `custom_prompt` and reproduces the old behaviour exactly, whatever the preset
  is set to.
- **Ranges differ.** alexcong allowed `temperature` down to 0 and used
  `seed = -1` for "random"; 1038lab's floors are 0.1 and 1. Both are clamped
  rather than passed through, since an out-of-range widget value fails
  validation on the new node.
- **Inputs are mapped by name, never by index.** alexcong's node has `image` at
  slot 0, but a workflow that converted `seed` to an input puts it at slot 1 —
  which is exactly where the target's `video` socket sits. A positional map
  would wire a seed into the video input, and nothing would look wrong until
  the captions came back wrong. Unmatched inputs are refused with a warning
  instead of being guessed.

`SkyCaptioner-V1` is the one model with no equivalent (it is not a Qwen-VL
checkpoint); it falls back to `Qwen2.5-VL-7B-Instruct` with a console warning.
A set `video_path` also warns, since that value cannot carry across.

Only `easy showAnything`, `StringToInt` and `Qwen2.5VL` were found in real
studio workflows; the rest are registered so a workflow nobody has opened yet still
has a path forward, and their mappings are reasoned from the node definitions
rather than observed on a live graph. `tests/verify_utility_nodes.py` covers
the ones that would corrupt a graph if they regressed.

### Removed nodes

**🦇 VRI Frame Picker** (`Bat_VriPicker`) has been removed. It was tied to
VRI (Volt Resource Identifier) pipeline paths, which meant nothing outside
our studio setup; that version now lives in the internal ETC suite. The
replacement here is **🦇 Frame Picker** (`Bat_FramePicker`) — same
contact-sheet UI, but driven by an ordinary filesystem path or `####`
sequence pattern, so it works on any machine.

---

## Credits

The utility, logic and conversion nodes were built so this pack could replace
two third-party packs in our installs. Several of them follow the *shape* of
nodes in those packs — the same job, comparable inputs, and in one case the
same operator labels — so that existing workflows migrate without changing
what they compute. Credit where it's due:

- **[ComfyUI-Easy-Use](https://github.com/yolain/ComfyUI-Easy-Use)** by
  [yolain](https://github.com/yolain) — the originals behind 🦇 Show Any
  (`easy showAnything`), 🦇 Show Tensor Shape (`easy showTensorShape`),
  🦇 Convert Any (`easy convertAnything`), 🦇 Compare (`easy compare`),
  🦇 Index Switch (`easy anythingIndexSwitch`) and the three list nodes
  (`easy lengthAnything` / `indexAnything` / `batchAnything`).
- **[comfyui-art-venture](https://github.com/sipherxyz/comfyui-art-venture)**
  by [sipherxyz](https://github.com/sipherxyz) — `StringToInt` /
  `StringToNumber`, which prompted the conversion nodes here (both now migrate
  to core's `ComfyNumberConvert`).
- **[rgthree-comfy](https://github.com/rgthree/rgthree-comfy)** by
  [rgthree](https://github.com/rgthree) — `display_any`, the ancestor of both
  core ComfyUI's `PreviewAny` and every "show me this value" node since.

**On licensing.** ComfyUI-Easy-Use is **GPL-3.0**; this pack is MIT. No code
was copied from it, and none of these nodes is a derivative work of it — each
was written from scratch against the public node signature (inputs, outputs,
widget order) so that migration is lossless. The only text carried across
verbatim is `🦇 Compare`'s ten operator labels (`"a == b"`, `"a > 0"`, …),
which are interface identifiers a migrated widget value has to match exactly
in order to keep meaning. If you would rather not have even that, the labels
can be renamed and the migration given a value map instead.

comfyui-art-venture ships no LICENSE file in the version we had installed, so
its terms are unstated; nothing was taken from it either way.

## Author

[BeeeFX](https://github.com/BeeeFX) · 2026

## Licence

MIT — see [LICENSE](../LICENSE). Use freely; attribution appreciated but
not required.
