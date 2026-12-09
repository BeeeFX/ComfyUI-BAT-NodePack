"""
One reading of a MASK input for the whole pack.

ComfyUI's MASK is (N,H,W), but other packs emit a bare (H,W), an (N,H,W,1) or
an (N,1,H,W). Nodes that only handled (H,W) read a (1,2160,3840,1) mask as
2160 "frames" of 3840x1 (Rescale: ~18 GB), or crashed on the shape. Every node
goes through `as_mask_batch` instead of reshaping by hand.
"""


def as_mask_batch(mask):
    """A MASK as (M,H,W). None stays None; (H,W) gains a batch axis; a
    single-channel axis, last or second, is dropped."""
    if mask is None:
        return None
    if mask.dim() == 2:
        return mask.unsqueeze(0)
    if mask.dim() == 4:
        return mask[..., 0] if mask.shape[-1] == 1 else mask[:, 0]
    return mask
