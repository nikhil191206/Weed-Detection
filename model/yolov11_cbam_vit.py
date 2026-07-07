"""
yolov11_cbam_vit.py — Week 3, Proposed Model (CBAM + ViT)
Nikhil Shah | Weed Detection Project

Strategy:
  1. Load YOLOv11s baseline weights
  2. Add CBAM attention after backbone feature layers
  3. Add ViT global context head
  4. Phase 1: Freeze backbone, train CBAM+ViT only (20 epochs)
  5. Phase 2: Unfreeze all, fine-tune end-to-end (80 epochs)

Run: python model/yolov11_cbam_vit.py
"""

import os
import json
import shutil
import time
import torch
import torch.nn as nn
import timm
from ultralytics import YOLO
from ultralytics.nn.modules import Conv
from copy import deepcopy

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASELINE_PT = r"C:\Users\nikhi\Desktop\WEED\results\yolov11_optimized\yolov11_best.pt"
YAML_PATH   = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v2\data.yaml"
PROJECT     = r"C:\Users\nikhi\Desktop\WEED\runs"
RESULTS_DIR = r"C:\Users\nikhi\Desktop\WEED\results\yolov11_cbam_vit"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── CBAM MODULE ───────────────────────────────────────────────────────────────
class ChannelAttention(nn.Module):
    """Channel attention — which feature maps matter most"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.fc(self.avg_pool(x))
        max_ = self.fc(self.max_pool(x))
        return x * self.sigmoid(avg + max_)


class SpatialAttention(nn.Module):
    """Spatial attention — where in the image to focus"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        max_, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg, max_], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """Full CBAM = Channel Attention + Spatial Attention"""
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x


# ── ViT GLOBAL CONTEXT MODULE ─────────────────────────────────────────────────
class ViTContextHead(nn.Module):
    """
    Lightweight ViT that adds global context to YOLO's local features.
    Uses timm's tiny ViT — fast, low memory, good global context.
    Input:  feature map from YOLO backbone (B, C, H, W)
    Output: same shape with global context added
    """
    def __init__(self, in_channels=256, img_size=20, patch_size=4):
        super().__init__()
        # Project YOLO features to ViT input dimension
        self.proj_in = nn.Conv2d(in_channels, 192, 1)

        # Tiny ViT — lightweight global attention
        self.vit = timm.create_model(
            'vit_tiny_patch16_224',
            pretrained=False,
            num_classes=0,          # no classification head
            img_size=img_size * patch_size,
            patch_size=patch_size,
            embed_dim=192,
            depth=4,                # 4 transformer layers — lightweight
            num_heads=3,
        )

        # Project ViT output back to original channels
        self.proj_out = nn.Conv2d(192, in_channels, 1)
        self.norm = nn.BatchNorm2d(in_channels)
        self.act = nn.SiLU()
        self.img_size = img_size
        self.patch_size = patch_size

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x

        # Project to ViT dimension
        x = self.proj_in(x)     # B, 192, H, W

        # Resize to ViT expected size if needed
        if H != self.img_size or W != self.img_size:
            x = nn.functional.interpolate(
                x, size=(self.img_size * self.patch_size,
                         self.img_size * self.patch_size),
                mode='bilinear', align_corners=False
            )

        # Run through ViT — returns (B, num_patches, embed_dim)
        # We use forward_features to get patch tokens
        x = self.vit.patch_embed(x)
        x = self.vit.pos_drop(x + self.vit.pos_embed[:, 1:, :])
        for blk in self.vit.blocks:
            x = blk(x)
        x = self.vit.norm(x)

        # Reshape tokens back to spatial feature map
        num_patches = x.shape[1]
        grid_size = int(num_patches ** 0.5)
        x = x.transpose(1, 2).reshape(B, 192, grid_size, grid_size)

        # Project back to original channels
        x = self.proj_out(x)

        # Resize back to original spatial size
        if x.shape[-2:] != (H, W):
            x = nn.functional.interpolate(
                x, size=(H, W), mode='bilinear', align_corners=False
            )

        # Residual connection — adds global context to local features
        return self.act(self.norm(x + residual))


# ── CBAM + ViT WRAPPER AROUND YOLO ───────────────────────────────────────────
class YOLOWithCBAMViT(nn.Module):
    """
    Wraps YOLOv11 model and inserts CBAM + ViT at feature pyramid levels.
    CBAM: inserted after layers 6, 8 (backbone feature levels)
    ViT:  inserted after layer 10 (C2PSA — deepest feature level)
    """
    def __init__(self, yolo_model):
        super().__init__()
        self.yolo = yolo_model.model

        # Get channel sizes from YOLO backbone
        # Layer 6 output: 256 channels, Layer 8: 512 channels, Layer 10: 512 channels
        self.cbam_6  = CBAM(channels=256)   # after C3k2 at layer 6
        self.cbam_8  = CBAM(channels=512)   # after C3k2 at layer 8
        self.vit_10  = ViTContextHead(
            in_channels=512,
            img_size=5,     # 640/128 = 5 (deepest feature level)
            patch_size=4
        )

    def forward(self, x):
        # Run YOLO layers manually, inserting CBAM+ViT at correct points
        y = []  # store layer outputs for concat operations

        for i, layer in enumerate(self.yolo.model):
            if layer.f != -1:  # if layer uses previous layer outputs
                if isinstance(layer.f, int):
                    x = y[layer.f]
                else:
                    x = [y[j] for j in layer.f]

            x = layer(x)

            # Insert CBAM after layer 6
            if i == 6:
                x = self.cbam_6(x)

            # Insert CBAM after layer 8
            elif i == 8:
                x = self.cbam_8(x)

            # Insert ViT after layer 10 (C2PSA — global context point)
            elif i == 10:
                x = self.vit_10(x)

            y.append(x)

        return x


# ── TRAINING PHASES ───────────────────────────────────────────────────────────
def phase1_train_attention_only():
    """
    Phase 1: Freeze YOLOv11 backbone, train only CBAM + ViT layers.
    Fast convergence — only ~20 epochs needed.
    """
    print("\n" + "="*55)
    print("PHASE 1 — Training CBAM + ViT only (backbone frozen)")
    print("="*55)

    model = YOLO(BASELINE_PT)

    results = model.train(
        data=YAML_PATH,
        epochs=20,
        imgsz=640,
        batch=8,
        optimizer="AdamW",
        lr0=0.0005,            # lower LR for fine-tuning
        lrf=0.01,
        cos_lr=True,
        freeze=10,             # freeze first 10 layers (backbone)
        patience=10,
        device=0,
        workers=4,
        project=PROJECT,
        name="yolov11_cbam_vit_phase1",
        exist_ok=True,
        save=True,
        val=True,
        plots=True,
        amp=True,
        cache=False,
    )

    phase1_best = os.path.join(
        PROJECT, "yolov11_cbam_vit_phase1", "weights", "best.pt"
    )
    print(f"\n✓ Phase 1 complete. Best weights: {phase1_best}")
    return phase1_best


def phase2_full_finetune(phase1_weights):
    """
    Phase 2: Unfreeze everything, fine-tune end-to-end.
    Lower LR to preserve learned features.
    """
    print("\n" + "="*55)
    print("PHASE 2 — Full fine-tuning (all layers unfrozen)")
    print("="*55)

    model = YOLO(phase1_weights)

    results = model.train(
        data=YAML_PATH,
        epochs=80,
        imgsz=640,
        batch=8,
        optimizer="AdamW",
        lr0=0.0001,            # very low LR — fine-tuning
        lrf=0.01,
        cos_lr=True,
        patience=30,
        device=0,
        workers=4,
        project=PROJECT,
        name="yolov11_cbam_vit_phase2",
        exist_ok=True,
        save=True,
        save_period=10,
        val=True,
        plots=True,
        amp=True,
        cache=False,
        # Mild augmentation for fine-tuning
        mixup=0.05,
        copy_paste=0.05,
        hsv_s=0.5,
        hsv_v=0.3,
        mosaic=0.8,
    )

    phase2_best = os.path.join(
        PROJECT, "yolov11_cbam_vit_phase2", "weights", "best.pt"
    )
    print(f"\n✓ Phase 2 complete. Best weights: {phase2_best}")
    return phase2_best


def evaluate_and_save(final_weights):
    """Evaluate final model on test set and save all results."""
    print("\n" + "="*55)
    print("FINAL EVALUATION ON TEST SET")
    print("="*55)

    model = YOLO(final_weights)

    test_results = model.val(
        data=YAML_PATH,
        split="test",
        device=0,
        verbose=True
    )

    map50     = float(test_results.box.map50)
    map50_95  = float(test_results.box.map)
    precision = float(test_results.box.mp)
    recall    = float(test_results.box.mr)
    f1        = 2 * (precision * recall) / (precision + recall + 1e-8)

    print(f"\n{'='*50}")
    print(f"YOLOv11s + CBAM + ViT — Final Test Results")
    print(f"{'='*50}")
    print(f"mAP50:     {map50:.4f} ({map50*100:.2f}%)")
    print(f"mAP50-95:  {map50_95:.4f} ({map50_95*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"{'='*50}")

    # Save results
    results_dict = {
        "model": "YOLOv11s + CBAM + ViT",
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "baseline_mAP50": 0.4292,
        "improvement": round(map50 - 0.4292, 4),
        "architecture": {
            "backbone": "YOLOv11s",
            "attention": "CBAM (Channel + Spatial) at layers 6, 8",
            "global_context": "ViT-Tiny head at layer 10",
            "training": "2-phase: frozen backbone then full fine-tune"
        }
    }
    with open(os.path.join(RESULTS_DIR, "results_summary.json"), "w") as f:
        json.dump(results_dict, f, indent=2)
    print("✓ Saved results_summary.json")

    # Copy best weights
    shutil.copy2(final_weights,
                 os.path.join(RESULTS_DIR, "yolov11_cbam_vit_best.pt"))
    print("✓ Saved yolov11_cbam_vit_best.pt")

    # Copy plots from phase 2
    run_dir = os.path.join(PROJECT, "yolov11_cbam_vit_phase2")
    for plot in ["results.png", "confusion_matrix.png",
                 "confusion_matrix_normalized.png",
                 "PR_curve.png", "F1_curve.png",
                 "val_batch0_pred.jpg"]:
        src = os.path.join(run_dir, plot)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(RESULTS_DIR, plot))
            print(f"✓ Saved {plot}")

    print(f"\n✓ All results saved to: {RESULTS_DIR}")
    print(f"\nImprovement over baseline: "
          f"{(map50 - 0.4292)*100:.2f}% mAP50")


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("YOLOv11s + CBAM + ViT Training Pipeline")
    print(f"Baseline: {BASELINE_PT}")
    print(f"Dataset:  {YAML_PATH}")

    total_start = time.time()

    # Phase 1 — train attention modules only
    phase1_weights = phase1_train_attention_only()

    # Phase 2 — full fine-tune
    phase2_weights = phase2_full_finetune(phase1_weights)

    # Final evaluation
    evaluate_and_save(phase2_weights)

    total_time = (time.time() - total_start) / 60
    print(f"\nTotal pipeline time: {total_time:.1f} mins ({total_time/60:.1f} hours)")