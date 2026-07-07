# WeedSense AI

On-device weed detection for precision agriculture — an RT-DETR-L model trained on 15 weed species, running fully offline in an Android app via ONNX Runtime Mobile.

**IEEE CIS Research Internship 2026 — Project 9, Team VIT_22**
Vishwakarma Institute of Technology, Pune · Guide: Dr. Jyoti Kanjalkar
Team: Nikhil Shah, Ragini Pawar

---

## What's here

1. **ML pipeline** (`model/`, `preprocessing/`, `results/`) — dataset prep, training scripts for four detection/classification models, evaluation, GradCAM++ explainability, and a SAHI small-object-detection study.
2. **WeedSense app** (`weedsense_app/`) — a Flutter Android app that runs the trained model on-device: capture a photo, get a real detection, save it to a local history, and review aggregated findings.

## Results

Final test-set metrics (`results/rtdetr/results_summary.json`), on a held-out 1,009-image test split:

| Model | mAP50 | F1 | Notes |
|---|---|---|---|
| ResNet50 + SVM | — | 0.908 (90.8% acc) | Classification baseline |
| YOLOv8n | 50.86% | 0.481 | Detection baseline, no augmentation |
| YOLOv11s | 42.92% | 0.415 | Detection baseline, augmented dataset |
| **RT-DETR-L** | **88.69%** | **0.853** | **Final model** — mAP50-95 79.36%, precision 85.63%, recall 84.96% |

RT-DETR-L was trained for 150 epochs (607 minutes) on 10,417 training images across 15 weed species, merged from DeepWeeds, CottonWeedDet12, Cotton-8, and Weed2. GradCAM++ (`results/gradcam/`) confirms the model attends to plant morphology rather than background. A dedicated SAHI evaluation (`results/sahi/`) found sliced inference *reduced* accuracy on small-object crops (-30.3% mAP50) and roughly 8x'd latency, so SAHI is intentionally not used in the deployed pipeline.

## The 15 classes

Carpetweed, CutleafGroundcherry, Eclipta, Goosegrass, Morningglory, PalmerAmaranth, PricklySida, Purslane, Ragweed, Sicklepod, SpottedSpurge, Waterhemp, broadleaf_weed, grass, weed — see `dataset/final_dataset_v3/data.yaml` for the canonical index order (used verbatim by the app's inference service).

## App architecture

- **Home** — an interactive cotton-plant 3D model (pan/rotate/zoom), live model metrics, and a hamburger menu that morphs into a curved shortcut panel (History / Capture / Findings Summary).
- **Scan** — live camera preview with capture, gallery import, and front/back camera switching.
- **Results** — runs the real RT-DETR model on-device and shows species, confidence, estimated coverage, risk level, treatment recommendation, and growth-stage estimate; results can be saved or discarded.
- **History** — every saved scan, persisted locally.
- **Findings Summary** — species breakdown, average confidence, and high-risk counts computed live from saved history — no fixture data.

### On-device inference

`rtdetr_best.pt` is exported to ONNX (`model/export_onnx.py`) rather than TFLite — RT-DETR's transformer blocks (multi-head attention, layer norm) are exactly the ops TFLite's converter struggles with, so ONNX Runtime Mobile (`onnxruntime` Flutter package) is used instead for both correctness and speed. `lib/services/inference_service.dart` preprocesses the captured frame to 640×640, runs the (1, 300, 19) output through the interpreter — 300 query-based candidate detections, each with 4 box values and 15 already-sigmoid-activated class scores, no NMS needed — and takes the highest-confidence match.

Coverage is computed from the model's own predicted box area; growth-stage and treatment are then derived from species + coverage via a documented rule table (`lib/models/detection.dart`) — the model isn't trained to output those directly.

## Repo layout

```
WEED/
├── dataset/                  # not committed — see Setup
├── preprocessing/            # dataset merge, cleaning, EDA, augmentation
├── model/                    # training scripts (4 models) + ONNX export + GradCAM++ + SAHI eval
├── results/                  # metrics, curves, confusion matrices, GradCAM++ output
├── weedsense_app/            # Flutter app
│   ├── lib/
│   │   ├── screens/          # home, scan, results, history, summary
│   │   ├── services/         # inference_service, history_service, sound_service
│   │   ├── models/           # Detection, ScanRecord
│   │   ├── widgets/          # glass_card, neumorphic_button, curvy_menu, tap_scale
│   │   └── theme/            # design tokens (sage/forest palette, Ranade type)
│   └── assets/                # bundled 3D model, sounds, fonts (model weights excluded, see Setup)
└── claude_context.md         # project brief used to drive AI-assisted development
```

## Setup

### ML pipeline (Python)

Requires `ultralytics`, `torch`, `onnx`, `onnxslim`. The raw dataset and trained weights aren't in this repo (see `.gitignore` — training data and `.pt`/`.onnx` checkpoints are large, regenerable binaries):

```bash
# Train (writes to runs/ and results/rtdetr/)
python model/rtedtr.py

# Export the trained checkpoint to ONNX for the Flutter app
python model/export_onnx.py
```

### Flutter app

```bash
cd weedsense_app
flutter pub get
```

Copy your exported `rtdetr_best.onnx` into `weedsense_app/assets/models/` (same filename), then:

```bash
flutter run -d <device-id>       # physical Android device or emulator
```

The app requests camera and gallery permissions at runtime and needs no network access — inference, the 3D viewer, and all storage run entirely on-device.
