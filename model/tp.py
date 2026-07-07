import torch

CKPT = r"C:\Users\nikhi\Desktop\WEED\runs\yolov11_baseline\weights\last.pt"

# Args that don't exist in your local ultralytics version
INVALID_ARGS = ['angle', 'cls_pw', 'quantize', 'compile', 'rle', 
                'end2end', 'distill_model', 'dis']

ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)

if "train_args" in ckpt:
    for arg in INVALID_ARGS:
        if arg in ckpt["train_args"]:
            print(f"Removing: {arg} = {ckpt['train_args'][arg]}")
            del ckpt["train_args"][arg]

torch.save(ckpt, CKPT)
print("✓ Checkpoint patched and saved.")