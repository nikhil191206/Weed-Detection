"""
export_tflite.py — Export the trained RT-DETR-L model to TFLite for
on-device inference in the Flutter app.

Run: python model/export_tflite.py
"""
from ultralytics import RTDETR

MODEL_PATH = r"C:\Users\nikhi\Desktop\WEED\results\rtdetr\rtdetr_best.pt"

if __name__ == "__main__":
    model = RTDETR(MODEL_PATH)
    exported_path = model.export(format="tflite", imgsz=640, int8=False)
    print(f"\n✓ Exported to: {exported_path}")
