import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from ultralytics import RTDETR
from pytorch_grad_cam.utils.image import show_cam_on_image

MODEL_PATH = r"C:\Users\nikhi\Desktop\WEED\results\rtdetr\rtdetr_best.pt"
TEST_IMG   = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v3\test\images"
TEST_LBL   = r"C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v3\test\labels"
OUTPUT_DIR = r"C:\Users\nikhi\Desktop\WEED\results\gradcam"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "individual"), exist_ok=True)

CLASS_NAMES = [
    'Carpetweed', 'CutleafGroundcherry', 'Eclipta', 'Goosegrass',
    'Morningglory', 'PalmerAmaranth', 'PricklySida', 'Purslane',
    'Ragweed', 'Sicklepod', 'SpottedSpurge', 'Waterhemp',
    'broadleaf_weed', 'grass', 'weed'
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = RTDETR(MODEL_PATH)
torch_model = model.model.to(DEVICE)
torch_model.train()
for m in torch_model.modules():
    if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
        m.eval()

# ── MANUAL GRADCAM++ ──────────────────────────────────────────────────────────
class ManualGradCAMPlusPlus:
    """
    Manual GradCAM++ implementation that hooks directly
    into RT-DETR's last conv layer without wrapper issues.
    """
    def __init__(self, model, target_layer_name="model.28.input_proj.2.0"):
        self.model = model
        self.activations = None
        self.gradients   = None

        # Find target layer by name
        self.target_layer = None
        for name, module in model.named_modules():
            if name == target_layer_name:
                self.target_layer = module
                break

        if self.target_layer is None:
            # Fallback to last conv
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    self.target_layer = module

        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)
        print(f"✓ Hooked into: {type(self.target_layer).__name__}")

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, img_tensor):
        self.model.zero_grad()

        # Forward pass with gradients
        with torch.enable_grad():
            img_tensor = img_tensor.requires_grad_(True)
            outputs = self.model(img_tensor)

            # Get a scalar to backprop through
            # Sum all output tensors that have gradients
            loss = torch.tensor(0.0, requires_grad=True).to(DEVICE)
            if isinstance(outputs, (list, tuple)):
                for out in outputs:
                    if isinstance(out, torch.Tensor) and out.requires_grad:
                        loss = loss + out.sum()
            elif isinstance(outputs, torch.Tensor) and outputs.requires_grad:
                loss = loss + outputs.sum()

            if loss.grad_fn is None:
                # Force gradient through activations directly
                loss = self.activations.sum()

            loss.backward()

        if self.gradients is None or self.activations is None:
            return None

        # GradCAM++ weights
        grads   = self.gradients  # (1, C, H, W)
        acts    = self.activations  # (1, C, H, W)

        # GradCAM++ formula
        grads_sq  = grads ** 2
        grads_cu  = grads ** 3
        denom     = 2 * grads_sq + acts * grads_cu
        denom     = torch.where(denom != 0, denom,
                                torch.ones_like(denom))
        alpha     = grads_sq / denom
        weights   = (alpha * torch.relu(grads)).mean(dim=(2, 3), keepdim=True)

        # Weighted combination
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # Normalize
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam


gradcam = ManualGradCAMPlusPlus(torch_model)


def preprocess(img_path, size=640):
    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_res = cv2.resize(img_rgb, (size, size))
    img_f   = img_res.astype(np.float32) / 255.0
    tensor  = torch.from_numpy(img_f).permute(2,0,1).unsqueeze(0).to(DEVICE)
    return img_rgb, img_res, img_f, tensor


def draw_boxes(img, results):
    out = img.copy()
    if results and len(results[0].boxes):
        h, w = out.shape[:2]
        oh, ow = results[0].orig_shape
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
            x1=int(x1*w/ow); x2=int(x2*w/ow)
            y1=int(y1*h/oh); y2=int(y2*h/oh)
            cv2.rectangle(out,(x1,y1),(x2,y2),(0,255,100),2)
            cv2.putText(out,f"{CLASS_NAMES[cls_id]} {conf:.2f}",
                        (x1,max(y1-5,10)),cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,(0,255,100),1)
    return out


# Find one image per class
print("Finding images per class...")
class_to_img = {i: None for i in range(len(CLASS_NAMES))}
all_imgs = [f for f in os.listdir(TEST_IMG)
            if f.lower().endswith(('.jpg','.jpeg','.png'))]

for img_file in all_imgs:
    lbl = os.path.join(TEST_LBL, os.path.splitext(img_file)[0]+".txt")
    if not os.path.exists(lbl): continue
    with open(lbl) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts)>=5:
                cls = int(float(parts[0]))
                if cls < len(CLASS_NAMES) and class_to_img[cls] is None:
                    class_to_img[cls] = img_file
    if all(v is not None for v in class_to_img.values()):
        break

found = sum(1 for v in class_to_img.values() if v is not None)
print(f"✓ Found {found}/{len(CLASS_NAMES)} classes")

# Generate GradCAM++
print("\nGenerating GradCAM++ heatmaps...")
class_results = {}

for cls_id, img_file in tqdm(class_to_img.items(), desc="GradCAM++"):
    if img_file is None: continue
    img_path = os.path.join(TEST_IMG, img_file)
    cls_name = CLASS_NAMES[cls_id]

    try:
        img_orig, img_res, img_f, tensor = preprocess(img_path)
        with torch.no_grad():
            det_results = model.predict(img_path, conf=0.25, verbose=False)

        cam = gradcam.generate(tensor)
        if cam is None:
            print(f"  ✗ {cls_name}: cam is None")
            continue

        cam_resized = cv2.resize(cam, (img_res.shape[1], img_res.shape[0]))
        cam_resized = np.clip(cam_resized, 0, 1)
        overlay     = show_cam_on_image(img_f, cam_resized, use_rgb=True)
        img_boxes   = draw_boxes(img_res.copy(), det_results)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.patch.set_facecolor('#0a0a0a')
        for ax, img, title in zip(axes,
            [img_boxes, cam_resized, overlay],
            ['Original + Detections', 'GradCAM++ Heatmap', 'Overlay']):
            if title == 'GradCAM++ Heatmap':
                ax.imshow(img, cmap='jet')
            else:
                ax.imshow(img)
            ax.set_title(title, color='white', fontsize=11)
            ax.axis('off')

        fig.suptitle(f"GradCAM++ — {cls_name} (Class {cls_id})",
                     color='#00ff88', fontsize=14, fontweight='bold')
        plt.tight_layout()
        out = os.path.join(OUTPUT_DIR, "individual",
                           f"gradcam_{cls_id:02d}_{cls_name}.png")
        plt.savefig(out, dpi=150, bbox_inches='tight',
                    facecolor='#0a0a0a', edgecolor='none')
        plt.close()

        class_results[cls_id] = {
            'name': cls_name, 'original': img_boxes,
            'cam': cam_resized, 'overlay': overlay
        }
        print(f"  ✓ {cls_name}")

    except Exception as e:
        print(f"  ✗ {cls_name}: {e}")

print(f"\n✓ Generated GradCAM for {len(class_results)}/{found} classes")

# Summary grid
if class_results:
    valid = list(class_results.items())
    n = len(valid); cols = 3
    rows = max(1, (n+cols-1)//cols)

    fig, axes = plt.subplots(rows, cols, figsize=(15, rows*4))
    fig.patch.set_facecolor('#0a0a0a')
    axes = np.array(axes).flatten()

    for idx, (cls_id, data) in enumerate(valid):
        axes[idx].imshow(data['overlay'])
        axes[idx].set_title(data['name'], color='#00ff88',
                            fontsize=10, fontweight='bold')
        axes[idx].axis('off')
    for idx in range(n, len(axes)):
        axes[idx].axis('off')

    fig.suptitle("GradCAM++ Overlays — RT-DETR-L | WeedSense AI",
                 color='white', fontsize=14, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "gradcam_overlays_grid.png")
    plt.savefig(out, dpi=150, bbox_inches='tight',
                facecolor='#0a0a0a', edgecolor='none')
    plt.close()
    print(f"✓ Grid saved: {out}")