# bat_sec — third-party attribution

Everything under this directory is **vendored third-party code**, not BAT pack
code. It is carried here so `Bat_SecSegmenter` runs without the upstream
`Comfyui-SecNodes` pack installed. Licensed under Apache 2.0 — see `LICENSE`.

| Component | Origin | Licence |
|---|---|---|
| `inference/` (SeC model, `modeling_sec.py`, `configuration_sec.py`, InternVL/InternLM2/Phi-3 code) | [OpenIXCLab/SeC-4B](https://huggingface.co/OpenIXCLab/SeC-4B) | Apache 2.0 |
| `inference/sam2/`, `configs/` | [SAM 2](https://github.com/facebookresearch/sam2) — Meta Platforms, Inc. | Apache 2.0 |
| `model_config/` | SeC-4B config + tokenizer files | Apache 2.0 |
| Packaging, lazy-hydra fix, local `_target_` registry | [9nate-drake/Comfyui-SecNodes](https://github.com/9nate-drake/Comfyui-SecNodes) v1.2.2 | Apache 2.0 |

## Re-vendoring

The tree is a **byte-identical rsync** of the upstream pack. To update:

```bash
SRC=/path/to/Comfyui-SecNodes
DST=ComfyUI-BAT-NodePack/bat_sec
rsync -a --exclude='__pycache__' $SRC/inference/    $DST/inference/
rsync -a --exclude='__pycache__' $SRC/configs/      $DST/configs/
rsync -a                         $SRC/model_config/ $DST/model_config/
cp $SRC/LICENSE $DST/LICENSE
```

Do **not** hand-edit the vendored files — in particular do not "correct" the
`inference.*` dotted strings in `configs/*.yaml`. They are lookup keys matched
against `LOCAL_CLASS_REGISTRY` in `inference/sam2_video_predictor.py`, not
import paths; the two sides only have to agree with each other. See
`__init__.py` for the full explanation of why the tree relocates unmodified.

BAT's own code lives outside this directory:

- `../bat_sec_runtime.py` — model discovery / load / cache / segmentation core
- `../bat_sec_segmenter.py` — the merged ComfyUI node
- `../bat_sec_advanced.py` — the advanced-parameters node

## Models

Weights are **not** vendored. `Bat_SecSegmenter` finds them through ComfyUI's
`sams` folder type, same as upstream:

```
ComfyUI/models/sams/SeC-4B-fp16.safetensors     (single file, recommended)
ComfyUI/models/sams/SeC-4B-bf16.safetensors
ComfyUI/models/sams/SeC-4B-fp32.safetensors
ComfyUI/models/sams/SeC-4B/                     (sharded HF layout)
```

Single-file checkpoints: <https://huggingface.co/VeryAladeen/Sec-4B>.

**Weights licence (studio decision, 9 Dec 2026).** The code here is Apache-2.0,
and the SeC-4B model card (`OpenIXCLab/SeC-4B`) declares apache-2.0. The
checkpoint's language model, however, is fine-tuned from
**Qwen2.5-3B-Instruct** (`model_config/config.json`, `llm_config._name_or_path`),
whose own licence is the *Qwen Research License* (non-commercial; "If you are
commercially using the Materials, you shall request a license from us"). This
was raised in the 9 Dec audit, and Baptiste decided to **keep SeC** in the
studio's pack ("Keep it"). Anyone re-evaluating it should start from these
two licence files, not from the SeC-4B card alone.

Nothing downloads by default (Dec 2026). With **SeC Advanced Params** →
`auto_download` on, `bat_sec_runtime.download_default_model` fetches from the
pinned commit `HF_REVISION` (never `main`) and checks the sha256 listed in
`HF_SHA256` (fp16: taken from the studio copy's Hugging Face download
metadata and confirmed by hashing the file); a mismatch is moved aside, never
loaded. Workflows saved with the Advanced node keep their own setting.

**Vendored fixes (Dec 2026)** in `inference/modeling_sec.py`: the propagation
loop's frame cache now keeps only frames near the current one plus the MLLM
memory frames (`evict_frame_cache`); upstream evicted the smallest index, which
going backward is the newest frame, so a backward pass kept every frame it
decoded. The MLLM memory list keeps only the entries the loop reads. Going
backward, the scene-change test compares each frame with the one processed
just before it (upstream used frame_idx - 1, the NEXT frame in that direction,
so re-grounding fired a frame early and backward passes crossed cuts).

**Frames for the tracker** are written at a long edge of at most 1024 px
(`SAM_FRAME_MAX` in `bat_sec_runtime.py`): SAM2 resizes to 1024 anyway.
Prompts are scaled in, mask logits are upsampled back to the clip's size.
FP8 checkpoints load as FP16 — upstream removed FP8 quantization because it
produced NaNs in the language model during scene-change detection.
