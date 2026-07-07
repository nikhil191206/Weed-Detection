"""
export_onnx.py — Export the trained RT-DETR-L model to ONNX for on-device
inference in the Flutter app via ONNX Runtime Mobile.

ONNX is the direct/native export target for RT-DETR (no lossy TF conversion
detour), which matters because RT-DETR's transformer blocks (multi-head
attention, layer norm) are exactly the ops that TFLite's converter/onnx2tf
path struggles with.

Run: python model/export_onnx.py
"""
from ultralytics import RTDETR

MODEL_PATH = r"C:\Users\nikhi\Desktop\WEED\results\rtdetr\rtdetr_best.pt"

if __name__ == "__main__":
    model = RTDETR(MODEL_PATH)
    exported_path = model.export(format="onnx", imgsz=640, simplify=True, opset=17)
    print(f"\n✓ Exported to: {exported_path}")
