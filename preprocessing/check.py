import torch
from ultralytics import RTDETR

MODEL_PATH = r"C:\Users\nikhi\Desktop\WEED\results\rtdetr\rtdetr_best.pt"
model = RTDETR(MODEL_PATH)
torch_model = model.model.train()

x = torch.randn(1, 3, 640, 640, requires_grad=True)

# Check which layers produce grad-enabled outputs
for name, module in torch_model.named_modules():
    if isinstance(module, torch.nn.Conv2d):
        last_conv_name = name
        last_conv = module

print(f"Last conv: {last_conv_name}")

# Register hook to capture output
captured = {}
def hook(module, input, output):
    captured['out'] = output
    captured['requires_grad'] = output.requires_grad
    
last_conv.register_forward_hook(hook)

with torch.enable_grad():
    out = torch_model(x)

print(f"Conv output requires_grad: {captured.get('requires_grad')}")
print(f"Model output type: {type(out)}")