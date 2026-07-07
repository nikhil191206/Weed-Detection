# WeedSense AI — Claude Code Context Document

> This document gives Claude Code full context about the WeedSense AI project.
> Read this entirely before writing any code.

---

## Project Overview

**WeedSense AI** is an end-to-end automated weed detection system for crop fields.
It consists of two parts:

1. **React Landing Page** — public-facing web showcase of the project
2. **Flutter Mobile App** — offline weed detection app for farmers

**Team:** Nikhil Shah (you) + Ragini Pawar
**Internship:** IEEE CIS Research Internship 2026 — Project 9, Team VIT_22
**Institution:** Vishwakarma Institute of Technology, Pune
**Guide:** Dr. Jyoti Kanjalkar

---

## What We've Built (ML Pipeline — COMPLETE)

### Datasets Used
- **DeepWeeds** — 17,509 images, 9 classes (Australian weed species), classification labels only
- **CottonWeedDet12** — 5,648 images, 12 classes, manual YOLO bounding box annotations
- **Cotton-8 Roboflow** — 4,440 images, broadleaf + grass classes, manual annotations
- **Weed2 Roboflow v4** — 2,788 images, generic weed class, manual annotations

### Final Dataset (final_dataset_v3)
```
Train:   10,417 images (augmented with Albumentations for class balance)
Val:      2,558 images
Test:     1,009 images
Classes:  15 weed species
Location: C:\Users\nikhi\Desktop\WEED\dataset\final_dataset_v3\
```

### Class Mapping
```
0:  Carpetweed          7:  Purslane
1:  CutleafGroundcherry 8:  Ragweed
2:  Eclipta             9:  Sicklepod
3:  Goosegrass          10: SpottedSpurge
4:  Morningglory        11: Waterhemp
5:  PalmerAmaranth      12: broadleaf_weed
6:  PricklySida         13: grass
                        14: weed
```

### Models Trained

| Model | mAP50 | F1 | Notes |
|-------|-------|-----|-------|
| ResNet50 + SVM | — | 0.908 (90.8% accuracy) | Classification baseline |
| YOLOv8n | 50.86% | 0.481 | Detection baseline, no augmentation |
| YOLOv11s | 42.92% | 0.415 | Detection baseline, augmented dataset |
| **RT-DETR-L** | **88.69%** | **0.853** | **Proposed model — FINAL** |

### Key Findings
- RT-DETR achieves 88.69% mAP50 on test set
- 96.6% small weed detection rate (SAHI not needed)
- TTA gave 0% improvement (RT-DETR's transformer handles it natively)
- GradCAM++ confirms model focuses on plant morphology, not background

### Results Location
```
C:\Users\nikhi\Desktop\WEED\results\
├── rtdetr\          ← rtdetr_best.pt (66.3MB), confusion_matrix, results.png
├── gradcam\         ← heatmaps for all 15 classes
├── yolov8n\         ← baseline results
└── yolov11_baseline\ ← baseline results
```

---

## Part 1 — React Landing Page

### Purpose
Public-facing showcase of WeedSense AI for the internship demo and poster presentation.

### Tech Stack — STRICT
```
Framework:     React (Vite)
UI Library:    shadcn/ui — MANDATORY, use for ALL components
Styling:       Tailwind CSS
3D/Animation:  ReactBits components (reactbits.dev)
Icons:         Lucide React
```

### Design System — NON-NEGOTIABLE

#### Color Palette
```css
--bg-primary:     #050d15    /* deep midnight */
--bg-secondary:   #0a1628    /* dark navy */
--accent-green:   #00ff88    /* bioluminescent green */
--accent-cyan:    #00d4ff    /* electric cyan */
--accent-gold:    #ffd700    /* detection gold */
--text-primary:   rgba(255,255,255,0.95)
--text-secondary: rgba(255,255,255,0.60)
--danger:         #ff4d4d
--warning:        #ffb020
```

#### Glassmorphism (apply to ALL cards/panels)
```css
background: rgba(255, 255, 255, 0.05);
border: 0.5px solid rgba(255, 255, 255, 0.12);
border-radius: 16px;
backdrop-filter: blur(20px);
-webkit-backdrop-filter: blur(20px);
box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3),
            inset 0 1px 0 rgba(255, 255, 255, 0.1);
```

#### Neumorphism (apply to buttons/interactive elements)
```css
/* Raised neumorphic button */
background: #0a1628;
border-radius: 12px;
box-shadow: 6px 6px 12px rgba(0, 0, 0, 0.5),
           -6px -6px 12px rgba(255, 255, 255, 0.03);

/* Pressed state */
box-shadow: inset 4px 4px 8px rgba(0, 0, 0, 0.5),
            inset -4px -4px 8px rgba(255, 255, 255, 0.03);
```

#### Typography
```css
--font-display: 'Inter', sans-serif;   /* headings — bold, tight tracking */
--font-body:    'Inter', sans-serif;   /* body — regular weight */
/* H1: 64px, weight 800, letter-spacing -2px */
/* H2: 48px, weight 700, letter-spacing -1px */
/* H3: 32px, weight 600 */
/* Body: 16px, weight 400, line-height 1.7 */
```

### Page Sections (in order)

#### 1. Hero Section
- Full viewport height
- ReactBits cube/particle animation as background
- Large headline: "WeedSense AI" with gradient text (#00ff88 → #00d4ff)
- Subheadline: "Precision Agriculture Intelligence — 88.69% mAP50"
- Two CTA buttons (shadcn Button): "View Demo" + "Read Paper"
- Floating glassmorphism stat cards: mAP50, Precision, Recall, F1

#### 2. Problem Statement
- Dark section with glassmorphism cards
- Three problem cards: Early Detection, Species Identification, Offline Deployment
- Icons from Lucide React

#### 3. Architecture / Pipeline
- Visual flow diagram showing: Dataset → Preprocessing → RT-DETR → Results
- Glassmorphism cards for each stage
- Animated connection lines between stages

#### 4. Model Comparison Table
- shadcn Table component
- Compare all 4 models: ResNet50+SVM, YOLOv8n, YOLOv11s, RT-DETR-L
- Highlight RT-DETR row with green accent border
- Metrics: mAP50, F1, Precision, Recall, Inference time

#### 5. GradCAM++ Explainability
- Section title: "Model Explainability"
- Grid of GradCAM++ heatmap images (from results/gradcam/)
- Caption explaining what the colors mean
- Glassmorphism image cards with hover lift effect

#### 6. Dataset Statistics
- shadcn Progress bars for class distribution
- 15 classes with their counts
- Animated counter numbers

#### 7. App Demo Section
- Mobile phone mockup showing Flutter app screens
- The 5 screens: Splash, Home, Scanning, Detection Result, Species Guide
- Dark glassmorphism phone frame

#### 8. Tech Stack
- Grid of technology cards (glassmorphism)
- Icons for: RT-DETR, PyTorch, Flutter, TFLite, SAHI, GradCAM++

#### 9. Footer
- Team info, guide name, institution
- IEEE CIS Research Internship 2026

### shadcn Components to Use
```
Button, Card, Badge, Progress, Table, Tabs,
Separator, Avatar, Tooltip, Dialog, ScrollArea
```

### File Structure
```
weedsense-landing/
├── src/
│   ├── components/
│   │   ├── ui/              ← shadcn components (auto-generated)
│   │   ├── Hero.tsx
│   │   ├── ModelComparison.tsx
│   │   ├── GradCAMSection.tsx
│   │   ├── AppPreview.tsx
│   │   ├── TechStack.tsx
│   │   └── Footer.tsx
│   ├── lib/
│   │   └── utils.ts
│   ├── App.tsx
│   ├── main.tsx
│   └── index.css          ← global CSS with glassmorphism variables
├── public/
│   └── gradcam/           ← copy heatmap images here
├── components.json        ← shadcn config
├── tailwind.config.ts
└── vite.config.ts
```

---

## Part 2 — Flutter Mobile App

### Purpose
Offline weed detection app for farmers. Works without internet.
Runs RT-DETR model as TFLite on device.

### Tech Stack
```
Framework:    Flutter (Dart)
ML Inference: tflite_flutter
Camera:       camera package
3D/Animation: Rive + flutter_animate + lottie
State:        Provider or Riverpod
```

### Design — Same as Landing Page
Dark glassmorphism + neumorphism. Same color palette.
See the Stitch prototype for screen designs.

### App Screens
1. **Splash** — 3D rotating sphere, "WeedSense AI" branding
2. **Home** — Stats cards, large scan button, bottom dock
3. **Camera/Scanning** — Live camera + radar sweep animation + progress gauge
4. **Detection Result** — Image + bounding box + species info + treatment
5. **Species Guide** — Scrollable list of 15 weed species

### TFLite Integration
```
Model file:  assets/models/rtdetr_best.tflite
Input:       640x640 RGB image, normalized 0-1
Output:      Bounding boxes + class scores
```

### File Ownership
```
Nikhil:
  lib/services/inference_service.dart   ← TFLite inference
  lib/widgets/bounding_box_overlay.dart ← detection box rendering
  lib/screens/scanning_screen.dart
  lib/screens/result_screen.dart

Ragini:
  lib/screens/home_screen.dart
  lib/screens/splash_screen.dart
  lib/screens/species_screen.dart
```

---

## What's Remaining


### Flutter App (Priority 2)
- [ ] Export RT-DETR to TFLite format
- [ ] Set up Flutter project
- [ ] Build inference_service.dart
- [ ] Build bounding_box_overlay.dart
- [ ] Integrate camera
- [ ] Build all 5 screens

### Paper Writing (Priority 3)
- [ ] Abstract
- [ ] Introduction + Literature Review (10 papers)
- [ ] Methodology
- [ ] Results + Discussion
- [ ] Conclusion

---

## Important Rules for Claude Code

1. **ALWAYS use shadcn/ui** for React components — never raw HTML divs for UI elements
2. **ALWAYS apply glassmorphism** to cards, panels, modals
3. **ALWAYS apply neumorphism** to buttons and interactive elements
4. **Dark theme only** — background must be #050d15 or #0a1628
5. **Accent color** — use #00ff88 (green) as primary accent throughout
6. **Never use white backgrounds** — this is a dark premium app
7. **Tailwind classes** for layout, custom CSS for glassmorphism/neumorphism effects
8. **TypeScript** for all React files (.tsx)
9. **No placeholder data** — use real model metrics from this document
10. **ReactBits components** for hero animations — import from reactbits.dev

---

## Real Metrics to Use in UI

```javascript
const metrics = {
  model: "RT-DETR-L",
  mAP50: 88.69,
  mAP5095: 79.36,
  precision: 85.63,
  recall: 84.96,
  f1: 85.30,
  inferenceMs: 8.5,
  parameters: "32M",
  trainImages: 10417,
  testImages: 1009,
  classes: 15,
  smallWeedDetection: 96.6,
}

const perClassResults = {
  "PalmerAmaranth":       99.1,
  "PricklySida":          97.0,
  "Waterhemp":            97.6,
  "Purslane":             96.9,
  "Eclipta":              98.6,
  "Morningglory":         94.4,
  "Goosegrass":           94.6,
  "CutleafGroundcherry":  91.5,
  "SpottedSpurge":        91.8,
  "Ragweed":              90.7,
  "Sicklepod":            95.6,
  "Carpetweed":           74.5,
  "broadleaf_weed":       59.4,
  "grass":                60.0,
}

const baselines = [
  { model: "ResNet50 + SVM",  accuracy: 90.80, mAP50: null,  f1: 0.908, inference: 9.69  },
  { model: "YOLOv8n",         accuracy: null,  mAP50: 50.86, f1: 0.481, inference: 7.4   },
  { model: "YOLOv11s",        accuracy: null,  mAP50: 42.92, f1: 0.415, inference: 15.1  },
  { model: "RT-DETR-L",       accuracy: null,  mAP50: 88.69, f1: 0.853, inference: 8.5   },
]
```

---

## Quick Start for Claude Code

```bash
# Initialize React landing page
npm create vite@latest weedsense-landing -- --template react-ts
cd weedsense-landing
npm install
npx shadcn@latest init
npm install tailwindcss @tailwindcss/vite lucide-react
```

Start with `Hero.tsx` first — the most important section.
Use the glassmorphism CSS variables defined above throughout.