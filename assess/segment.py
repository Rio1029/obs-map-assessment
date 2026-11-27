#!/usr/bin/env python3
"""2D labels for S(v): OneFormer (ADE20K weights, not fine-tuned on Replica) on each keyframe.

Each pixel keeps the top --topk classes and their probabilities. The probability is
sum_q softmax(class_q) * sigmoid(mask_q), normalised over classes, i.e. OneFormer's semantic
inference without the final argmax. Storing all 150 classes would take ~90 MB per frame.

    <scene>/<out_name>/frame_00000.npz   cls (HxWxk uint8, ADE20K id), prob (HxWxk float16)
    <scene>/<out_name>_classes.json      model name and id -> name

    python assess/segment.py --scene data/room_0 --run runs/room_0 \
        --model shi-labs/oneformer_ade20k_swin_large --out_name semantic_oneformer_L
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frames import keyframe_indices  # noqa: E402


def class_probs(model, processor, img, device):
    """RGB image -> CxHxW class probabilities (sum to 1 per pixel)."""
    inp = processor(images=img, task_inputs=["semantic"], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inp)
    cls = out.class_queries_logits[0].softmax(-1)[:, :-1]   # Q x C, drop no-object
    mask = out.masks_queries_logits[0].sigmoid()            # Q x h x w
    seg = torch.einsum("qc,qhw->chw", cls, mask)
    seg = F.interpolate(seg[None], size=(img.height, img.width), mode="bilinear", align_corners=False)[0]
    return seg / seg.sum(0, keepdim=True).clamp_min(1e-8)


def main():
    ap = argparse.ArgumentParser(description="Per-frame OneFormer class probabilities for S(v).")
    ap.add_argument("--scene", required=True, help="scene folder with rgb/")
    ap.add_argument("--run", default=None, help="SLAM output folder; if given, only its keyframes are segmented")
    ap.add_argument("--model", default="shi-labs/oneformer_ade20k_swin_large")
    ap.add_argument("--out_name", default="semantic_oneformer_L")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 6e9 else "cpu"
    processor = OneFormerProcessor.from_pretrained(a.model)
    model = OneFormerForUniversalSegmentation.from_pretrained(a.model).to(device).eval()
    names = {int(k): v for k, v in model.config.id2label.items()}

    out_dir = os.path.join(a.scene, a.out_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(a.scene, f"{a.out_name}_classes.json"), "w") as fp:
        json.dump({"model": a.model, "id_to_name": names}, fp, indent=1)

    if a.run:
        ids = keyframe_indices(a.run, a.fps)
    else:
        ids = sorted(int(f[6:11]) for f in os.listdir(os.path.join(a.scene, "rgb")) if f.endswith(".png"))
    t0 = time.time()
    for n, i in enumerate(ids):
        path = os.path.join(out_dir, f"frame_{i:05d}.npz")
        if os.path.exists(path):  # existing frames are kept, so new views can be added later
            continue
        img = Image.open(os.path.join(a.scene, "rgb", f"frame_{i:05d}.png")).convert("RGB")
        p, c = class_probs(model, processor, img, device).topk(a.topk, dim=0)
        np.savez_compressed(path, cls=c.permute(1, 2, 0).cpu().numpy().astype(np.uint8),
                            prob=p.permute(1, 2, 0).cpu().numpy().astype(np.float16))
        if n % 20 == 0:
            print(f"[segment] {n + 1}/{len(ids)} frames, {time.time() - t0:.0f} s", flush=True)
    print(f"[segment] {len(ids)} frames ({a.model}, {device}) -> {out_dir}")


if __name__ == "__main__":
    main()
