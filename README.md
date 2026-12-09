<p align="center">
  <img src="docs/assets/bat-banner.svg" alt="BAT — Video, animation and compositing tools for ComfyUI" width="100%">
</p>

# 🦇 ComfyUI-BAT-NodePack

[![50 nodes](https://img.shields.io/badge/nodes-50-13b8ad?style=flat-square)](#all-nodes)
[![Last commit](https://img.shields.io/github/last-commit/BeeeFX/ComfyUI-BAT-NodePack?style=flat-square&label=updated)](https://github.com/BeeeFX/ComfyUI-BAT-NodePack/commits/main/)
[![GitHub stars](https://img.shields.io/github/stars/BeeeFX/ComfyUI-BAT-NodePack?style=flat-square)](https://github.com/BeeeFX/ComfyUI-BAT-NodePack/stargazers)
[![MIT license](https://img.shields.io/github/license/BeeeFX/ComfyUI-BAT-NodePack?style=flat-square)](LICENSE)
[![Download ZIP](https://img.shields.io/badge/download-ZIP-2671be?style=flat-square)](https://github.com/BeeeFX/ComfyUI-BAT-NodePack/archive/refs/heads/main.zip)

BAT is my ComfyUI node pack for video, animation, masking, and compositing. Many nodes have previews and editors directly on the graph.

**On-node editors · BAT Profiler**

[Highlights](#highlights) · [All nodes](#all-nodes) · [Install](#install) · [Example workflows](#example-workflows) · [Help](#help)

## Highlights

### Load and export

**Loader** reads stills, sequences, folders, movies, and layered EXRs. **Video Loader** offers visual trimming. **Video Combine** exports video, GIF, WebP, or image sequences.

For EXRs, **EXR Layer** selects passes and **Cryptomatte Matte** builds masks from clicked points. Audio and alpha are available where the source supports them.

![BAT Video Loader and Video Combine showing trim controls and an inline video preview](docs/assets/bat-video-loader-combine.png)

*Video Loader → Video Combine.*

### Keyframed adjustments and masks

**Animated Crop**, **Animated Grade**, and **Roto** put keyframes on the node, each with its own easing (linear, ease in/out, hold). **Uncrop** places a processed crop back into its source frame.

![Full workflow connecting Loader, Animated Crop, Animated Grade, Uncrop, and Video Combine](docs/assets/bat-animated-crop-grade.png)

*Animated Crop → Animated Grade → Uncrop.*

![Full workflow connecting Loader, Roto, Animated Grade, and Video Combine](docs/assets/bat-roto-masked-grade.png)

*Roto mask → Animated Grade.*

### Compositing nodes

**Grade**, **Advanced Blend**, **Layered Images**, and **Rescale** cover common compositing tasks. The HDR nodes handle exposure-bracket reconstruction and tonal blending.

### Line extraction

**Lines** extracts lines and edges for ControlNet or comp: Canny, soft edges (XDoG, TEED, HED), line art for photos, anime and manga, and straight lines (M-LSD), picked from one dropdown with a live preview of the result. `resolution` sets the detail level; the lines come out at the input image's size (`match_input_size`), or switch that off to choose `output_resolution`. In fullscreen, its settings stay at hand in a panel beside the picture. It replaces the line extractors of `comfyui_controlnet_aux`: old workflows using them open as Lines with the same settings and give the same lines (TEED, PiDiNet and AnyLine excepted; see [model setup](#optional-features)).

### Pose

**Pose** turns people (or animals) into pose keypoints for ControlNet: it finds each person, places their body, hand and face points, and draws them in the standard 18-point format ControlNet pose models are trained on. Pick the model from one dropdown, switch body, hands and face on or off, and watch the live preview update; moving `confidence`, `line_scale` or the toggles only redraws the cached detections. Output size follows the same rules as Lines (`match_input_size`, else `output_resolution`), and the drawing stays crisp at any size. The second output is the keypoints themselves (`POSE_KEYPOINT`). It replaces the pose preprocessors of `comfyui_controlnet_aux`; see [Pose details](#pose-details).

### Object segmentation

**SAM 3.1 Segmenter** shows the mask live as you click the object, or finds it from a description ("person"), then tracks it through the clip in both directions. It runs on ComfyUI's built-in SAM 3.1; see [model setup](#optional-features). **SeC Segmenter** is slower but finds the object again across hard edit cuts; it needs [extra setup](#optional-features). If its editor shows no picture, run it once without points: it stops at once, before loading the model, and puts the clip in the editor so you can click the object.

### Keying clean-up

**Despill** removes screen spill from a keyed foreground and reviews the key on the node: comp, alpha, premultiplied and spill views with zoom to real pixels. Built for CorridorKey 2, where changing the despill no longer re-keys the clip. **Matte Temporal Smooth** takes frame-to-frame flicker out of a matte without smearing moving edges. **Merge Mattes** combines two mattes (say CorridorKey 2 and MEMatte) without the over-brightening of an add: the second only fills the first's holes and adds detail near its edge.

### Profiler

**BAT Profiler** shows per-node time, RAM, and VRAM in the sidebar. It records run history and can copy a report.

### VACE Batch Tool for WAN VACE 2.1

**VACE Batch Tool** places image and mask keyframes into a WAN VACE 2.1 batch, with fill and premultiplication controls.

## All nodes

Names match the Add Node menu; the 🦇 prefix is omitted here.

[Loading](#loading-media) · [Video](#video-and-frames) · [Animation](#crop-animation-and-masks) · [Compositing](#colour-and-compositing) · [Segmentation](#segmentation) · [WAN / VACE](#wan-and-vace) · [Helpers](#workflow-helpers) · [Graph utilities](#graph-utilities)

### Loading media

| Node | Use it to… |
| --- | --- |
| **Loader** | Load stills, sequences, folders, movies, and layered EXRs. |
| **EXR Layer** | Extract a named EXR pass. |
| **Cryptomatte Matte** | Make an EXR object mask from clicked points. |

### Video and frames

| Node | Use it to… |
| --- | --- |
| **Video Loader** | Preview and trim video, with audio and alpha. |
| **Video Combine** | Export video, GIF, WebP, or image sequences. |
| **Frame Picker** | Choose a frame from a contact sheet. |
| **Framehold** | Pick, reorder or repeat frames of a batch by index. |
| **Video Grid Split** | Split video into overlapping grid regions. |
| **Video Grid Merge** | Reassemble Grid Split tiles, feathering the overlaps. |
| **Batch Format** | Match frame counts for supported video models. |

### Crop, animation, and masks

| Node | Use it to… |
| --- | --- |
| **Crop** | Draw a crop for later Uncrop. |
| **Animated Crop** | Keyframe a moving crop. |
| **Uncrop** | Return a processed crop to its source. |
| **Animated Grade** | Keyframe colour adjustments. |
| **Roto** | Draw animated Bézier masks. |
| **Grow Mask** | Expand mask edges. |
| **Erode Mask** | Shrink mask edges. |
| **Matte Temporal Smooth** | Remove frame-to-frame flicker from a matte. |
| **Despill** | Despill a keyed foreground (average, limit to max/min, luminance restore); review comp, alpha and spill; spill-map output. |
| **Merge Mattes** | Combine two mattes: fill holes and add edge detail from the second, keep everything in the first. |

### Colour and compositing

| Node | Use it to… |
| --- | --- |
| **Grade** | Adjust blackpoint, lift, gain, and gamma, Nuke-style. |
| **Advanced Blend** | Blend images; mix tone and detail separately. |
| **Layered Images** | Composite up to eight masked layers. |
| **Rescale** | Resize image and mask while comparing at a fixed viewing size. |
| **Lines** | Extract lines and edges for ControlNet or comp, with a live preview. |
| **Pose** | Pose keypoints (body, hands, face, or animals) for ControlNet, with a live preview. |
| **Exposure Bracket** | Prepare exposures for LTX HDR reconstruction. |
| **Exposure Merge** | Merge reconstructed passes into linear HDR. |
| **HDR Tonal Composite** | Blend reconstructed shadows and highlights into a shot. |

The HDR nodes work with a separate LTX reconstruction workflow. Export their linear output in a suitable format such as EXR.

### Segmentation

| Node | Use it to… |
| --- | --- |
| **SAM 3.1 Segmenter** | Click or describe an object, see the mask live, track it. |
| **SAM 3.1 Advanced Params** | Set model, direction, detection and tracking options. |
| **SeC Segmenter** | Track an object mask through video, across cuts. |
| **SeC Advanced Params** | Set model, device, and tracking options. |

### WAN and VACE

| Node | Use it to… |
| --- | --- |
| **VACE Batch Tool** | Arrange WAN VACE 2.1 image and mask keyframes. |
| **WAN Context Calculator** | Set context, stride, and overlap. |
| **WAN Batch Format** | Prepare and pad a WAN video batch. |
| **Batch Crop** | Remove padding after generation. |
| **Wan Reference Aligner** | Align references with WAN context windows. |

### Workflow helpers

| Node | Use it to… |
| --- | --- |
| **Points Editor** | Place labelled points on an image. |
| **Filename Prefix** | Build output names from workflow context. |
| **Bypass Switch** | Toggle bypass for node groups and backdrops. |

### Graph utilities

| Node | Use it to… |
| --- | --- |
| **Show Any** | Display a value and pass it through; says why when there is nothing to show. Bypass it (Ctrl+B) to park it in a template. |
| **Show Tensor Shape** | Show a tensor's shape, range, and memory use. |
| **Convert Any** | Convert to text, number, or boolean. |
| **Any to String** | Render a value as text or JSON. |
| **Number to String** | Format numbers with padding and precision. |
| **Compare** | Compare values for a boolean output. |
| **Index Switch** | Select one of ten inputs; others don't run. |
| **List Length** | Count items or frames. |
| **List Index** | Select an item or frame. |
| **List Batch** | Join lists or image batches. |
| **List Length (list)** | Count the items in a ComfyUI list, e.g. Grid Split's tiles. |

To pick or join items of a ComfyUI list, use core's **Get Item From List** and **Create List**.

**Also included, without adding a node:**

- **BAT Profiler:** per-node timing and memory in the sidebar.
- **Canvas zoom:** a wider zoom range under **Settings → 🦇 BAT → Canvas** (Nodes 2.0 keeps the stock floor unless you change it).
- **Run selected outputs:** **Alt+Enter** queues selected output branches.
- **Larger editors:** maximise an editor; **Esc** exits.

## Install

Clone into your active ComfyUI installation's `custom_nodes` folder, then restart:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/BeeeFX/ComfyUI-BAT-NodePack.git
```

For Desktop, use its active `custom_nodes` folder. Downloading the repository ZIP also works; keep `__init__.py` at the folder root. Search the Add Node menu for **BAT** or 🦇.

### Optional features

Install these with the Python environment that runs ComfyUI:

- **EXR:** `python -m pip install OpenImageIO`, for EXR in Loader and Frame Picker. Other formats work without it.
- **SeC:** `python -m pip install -r requirements.txt`. Restart after installation. The model (`SeC-4B-fp16.safetensors`, about **7.35 GB**) goes in `models/sams/`. It doesn't download by itself: place it by hand (the error names the command and the path), or connect **SeC Advanced Params** and turn on `auto_download`, which fetches a pinned revision and checks its sha256 (only where downloads are allowed: see **Model downloads** below). See [model setup](bat_sec/NOTICE.md#models).

- **SAM 3.1:** needs a ComfyUI with built-in SAM 3.1 (core 0.20.1 and later have it). Put `sam3.1_multiplex_fp16.safetensors` from [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) in `models/checkpoints`. Nothing to pip-install. The weights are under Meta's SAM Licence (commercial use allowed; military, weapons and ITAR uses prohibited).

- **Lines:** Canny, XDoG and standard lineart need nothing. The model filters (TEED, HED, lineart realistic / anime / manga, M-LSD) need their weights in `models/lines/` (0.25–218 MB each, about 460 MB in all). Place them by hand (the error names the URL and the path), or turn on `auto_download` where downloads are allowed (see **Model downloads** below): it fetches them from pinned URLs checked against a sha256. Every weight is MIT or Apache-2.0: see [bat_lines_nets/NOTICE.md](bat_lines_nets/NOTICE.md). TEED uses its author's weights rather than the non-commercial copy `comfyui_controlnet_aux` downloads, so migrated TEED lines look different; PiDiNet (research-only licence) and AnyLine migrate to TEED.

- **Pose:** needs `onnxruntime` in ComfyUI's Python (`python -m pip install onnxruntime-gpu`, or `onnxruntime` for CPU only). The weights (55–229 MB each, about 830 MB for all five) go in `models/pose/`. Place them by hand (the error names the URL and the path), or turn on `auto_download` where downloads are allowed (see **Model downloads** below): it fetches them from pinned URLs checked against a sha256. See [Pose details](#pose-details).

**Model downloads.** BAT never downloads weights unless the session's environment sets `BAT_ALLOW_DOWNLOADS=1` (off by default) **and** the node's `auto_download` is on. Without both, a node with missing weights stops and says which file to put where, and an old workflow saved with `auto_download` on says that downloads are off. A download never lands inside the ComfyUI install or this pack, even when that folder is writable: weights belong in the shared model library (point the `sams`, `lines` and `pose` keys of `extra_model_paths.yaml` at it).


### Pose details

**Models** (`model`), all with Apache-2.0 weights; licences and sources are listed in `models/pose/LICENSES.md`:

| Choice | Points | Weights |
| --- | --- | --- |
| **DWPose-L** (default) | body, feet, hands, face (133) | `pose/dwpose/dw-ll_ucoco_384.onnx` |
| **RTMW-l\*** | the same 133, a newer model | `pose/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx` |
| **Body only (RTMPose-x)** | body (17) | `pose/rtmpose/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.onnx` |
| **Animal (RTMPose AP-10K)** | animal body (17) | `pose/rtmpose_animal/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.onnx` |

People and animals are found by YOLOX-L (`pose/yolox/yolox_l.onnx`, COCO's 80 classes; animals are its ten animal classes, so species COCO lacks may be missed). *Animal pose model trained on AP-10K (Yu et al., NeurIPS 2021), CC BY 4.0. Model weights by OpenMMLab (RTMPose), Apache-2.0.* The whole-body models were trained partly on COCO-WholeBody, whose annotations are for non-commercial research; the studio judges by the weights licence, and `models/pose/LICENSES.md` records that decision. The OpenMMLab models are published as zips: the node checks the zip's sha256, keeps its `end2end.onnx` under the name above, and checks that too. The models run on the GPU through onnxruntime's CUDA provider when it is available, otherwise on the CPU (`BAT_POSE_ORT_DEVICE=cpu` forces the CPU). ComfyUI's **Unload models** releases them.

**Drawing.** The picture is the pack's own implementation of the standard pose format, written from the format's specification (point order, limb pairs, colours, widths), not from an existing drawing library. `line_scale` 1 is the standard look at the processing size (`resolution`); widths follow the output size, so a 4K output looks like the 512 px drawing scaled up. xinsr's SDXL pose ControlNet was trained with thicker sticks: use `line_scale` 2 at a `resolution` of 500–999 px and 3 at 1000–1999 px (`comfyui_controlnet_aux`'s `scale_stick_for_xinsr_cn` did the same, by the canvas's side). Nothing found on a frame gives a black frame.

**Preview while a job runs.** Changing the model, resolution or frame in the preview needs the models again; while a job is running the preview waits for it instead of taking the GPU ("A job is running…"), then updates. Style, size and confidence changes redraw at once from the cached detections.

**Animals.** When the detector finds no animal, the animal model tries the whole frame; if its points' mean confidence is under `confidence`, that frame is black, its keypoints are empty, and the node says "no animal found on frame N" in its preview bar (and a notification).

**Keypoints output** (`POSE_KEYPOINT`): a list with one dict per frame, `{"people": [{"pose_keypoints_2d", "face_keypoints_2d", "hand_left_keypoints_2d", "hand_right_keypoints_2d", "foot_keypoints_2d"}], "canvas_width", "canvas_height"}`. Each list is flat `x, y, confidence` in **pixels of the output image** (absolute, not 0–1: the convention core ComfyUI's pose nodes read, with the canvas size alongside to normalise if needed). Body is 18 points; face is 70 (68 landmarks, then the right and left eye, as core ComfyUI lays it out); hands 21 each; feet 6 (whole-body models). Points under `confidence` are `0, 0, 0`; confidences are capped at 1. A part the model can't give, or that is switched off, keeps its full length with every point `0, 0, 0` (18, 70 or 21 points), so consumers that reshape the lists keep working. The hands follow COCO-WholeBody: `hand_left_keypoints_2d` is the person's left hand; core ComfyUI's SDPose node labels the same two hands the other way round. Animals use `{"animals": [[x, y, c × 17], …], "canvas_width", "canvas_height"}` in the AP-10K point order.

**Migrating from comfyui_controlnet_aux.** Old workflows open as Pose: `DWPreprocessor` and `OpenposePreprocessor` become DWPose-L, `AnimalPosePreprocessor` becomes the animal model. The hand/body/face switches, `resolution` and both output links carry over, the output stays at the processing size as before, and `scale_stick_for_xinsr_cn` becomes the matching `line_scale`. `OpenposePreprocessor` used older, non-commercial models, so its skeletons now come from DWPose-L and can differ.

## Example workflows

| Goal | Nodes |
| --- | --- |
| **Trim and export** | Video Loader → Video Combine; connect frame rate and audio. |
| **Moving crop** | Animated Crop → processing → Uncrop; also connect `crop_info`. |
| **EXR pass** | Loader → EXR Layer → processing. |
| **Object mask** | Loader → Points Editor + Cryptomatte Matte. |
| **Tracked mask** | Video Loader → SAM 3.1 Segmenter (or SeC Segmenter for cut-heavy clips). |
| **Clean key** | CorridorKey 2 (despill 0) → Matte Temporal Smooth → Despill. |
| **Two-model matte** | CorridorKey 2 alpha + MEMatte alpha → Merge Mattes. |

## Help

<details>
<summary><strong>Nodes missing after install</strong></summary>

Check the active `custom_nodes` folder, restart ComfyUI, and look for a BAT import error in the startup log.

</details>

<details>
<summary><strong>Older BAT or Volt workflows</strong></summary>

**Batch Format** replaces **Video Batch Format** and **WAN Batch Frame Format**. **Batch Crop** was **WAN Batch Crop**; **Frame Picker** replaces **VRI Frame Picker**. Legacy `Volt_*` nodes need the separate ETC migration tool or manual replacement.

</details>

For bugs or suggestions, [open an issue](https://github.com/BeeeFX/ComfyUI-BAT-NodePack/issues). Include the node name and a small workflow or screenshot.

More detail: [technical notes](docs/technical-notes.md).

---

Made by [BeeeFX](https://github.com/BeeeFX).

BAT code is [MIT licensed](LICENSE). The bundled SeC stack has separate [third-party attribution and licensing](bat_sec/NOTICE.md); model weights are downloaded separately.
