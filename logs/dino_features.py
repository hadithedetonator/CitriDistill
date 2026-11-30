"""DINOv2 image features for the Thesis 2 teacher experiment (runs in the separate PyTorch env ~/dino_env).
Input: a .npy file with uint8 images (N, H, W, 3). Output: a .npy file with float32 features (N, 1536) =
[CLS token after the final layer norm, mean of the patch tokens], the standard DINOv2 linear-probe features.
    ~/dino_env/bin/python logs/dino_features.py in.npy out.npy [--model facebook/dinov2-base]
"""
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--model", default="facebook/dinov2-base")
ap.add_argument("--batch", type=int, default=64)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained(a.model).to(dev).eval()
X = np.load(a.inp, mmap_mode="r")
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
feats = []
with torch.no_grad():
    for i in range(0, len(X), a.batch):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + a.batch])).to(dev).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        h = model(pixel_values=(x - mean) / std).last_hidden_state          # (B, 1 + patches, D), final layer norm applied
        feats.append(torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1).float().cpu().numpy())
np.save(a.out, np.concatenate(feats).astype(np.float32))
print(f"dino features: {len(X)} images -> {a.out}")
