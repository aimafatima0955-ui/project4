# Project 4 – Image or Text Recognition (Basic)
### DecodeLabs, Batch 2026

A dual-path AI perception pipeline that proves a machine can "see" —
either by reading text (OCR) or by locating physical objects (Object
Detection) — with every result validated against an 80% confidence
gate before being trusted.

---

## Files

| File | Purpose |
|---|---|
| `ocr_recognition.py` | Path 1 — Optical Character Recognition (pytesseract) |
| `object_detection.py` | Path 2 — Object Detection (MobileNet-SSD via cv2.dnn) |
| `sample_invoice_raw.png` | Sample "raw" input for OCR (noisy + tilted, simulates a real scan) |
| `sample_object.jpg` | Sample input for object detection (street/farm scene) |
| `models/deploy.prototxt`, `models/mobilenet_iter_73000.caffemodel` | Pre-trained MobileNet-SSD weights (Transfer Learning — trained on the VOC dataset, downloaded from the model's public GitHub repo) |
| `debug_1_grayscale.png` … `debug_4_deskewed.png` | Intermediate outputs of each OCR pre-processing stage |
| `detection_output.png` | Final annotated output of the object detection pipeline |
| `RESULTS.md` | Full sample run logs for both paths |

---

## Path 1: OCR Pipeline

**Engine:** `pytesseract` — Python wrapper for Google's Tesseract engine
(CNN + bi-directional LSTM).

**Steps (The Logic Skeleton):**
1. **Grayscale Conversion** — collapses the 3D RGB matrix into a 1D intensity matrix.
2. **Gaussian Blur** — smooths noise/artifacts before thresholding.
3. **Adaptive Thresholding (Otsu's Method)** — forces every pixel to pure black or white:
   ```
   IF pixel_intensity >= cutoff: pixel = 255 (white)
   IF pixel_intensity <  cutoff: pixel = 0   (black)
   ```
4. **Deskewing** — detects and corrects any rotation so text sits on a horizontal baseline.
5. **OCR + 80% Confidence Gate** — every word gets a confidence score; anything below 80% is dropped, not trusted.

**Run it:**
```bash
python3 ocr_recognition.py sample_invoice_raw.png
```

---

## Path 2: Object Detection Pipeline

**Backbone:** MobileNet v3 (depthwise separable convolutions — optimized for
real-time inference on edge devices with minimal compute).

**Steps:**
1. **Blob Construction** — `cv2.dnn.blobFromImage()` performs mean subtraction and scales the image to the required 300×300 network input.
2. **Single Shot Detection** — one forward pass returns all bounding boxes and class probabilities (Softmax) in one go — no multiple passes needed.
3. **Coordinate Scaling** — normalized (0–1) output coordinates are multiplied by the image's actual pixel width/height to draw real bounding boxes.
4. **80% Confidence Gate** — the same `if confidence >= 0.80` rule filters out unreliable / false-positive detections.

**Run it:**
```bash
python3 object_detection.py sample_object.jpg
```

---

## The 80% Confidence Gate (Gatekeeper Rule)

Both paths implement the exact rule specified in the project brief:
```python
if confidence >= 0.80:
    draw_box_and_label()   # accept
else:
    drop_detection()       # reject
```
This is the "absolute minimum standard" — it minimizes false positives
at the cost of occasionally dropping a borderline-correct detection
(the standard precision/recall trade-off).

---

## Milestone Validation Checklist (per the Gatekeeper Rule slide)

- [x] **Library Integration** — pytesseract and cv2.dnn both integrated, error-free.
- [x] **Pre-Processing Integrity** — Grayscale + Adaptive Thresholding demonstrably executed (see `debug_*.png` stages).
- [x] **Accuracy Benchmarking** — minimum validated confidence of 80% enforced on all outputs.
- [x] **Visual Confirmation** — legible OCR text reconstructed; accurate bounding boxes with labels drawn (`detection_output.png`).

---

## Notes on Data

- No dataset file was provided for this project (unlike Project 3), because
  Project 4 works on **raw unstructured visual data** (images), not tabular
  data — so a sample invoice image and a sample photo were generated/sourced
  to demonstrate the pipeline end-to-end.
- The MobileNet-SSD model weights are a **pre-trained model** (Transfer
  Learning, as specified in the brief) — trained on the public VOC dataset,
  not trained from scratch, exactly as the slides recommend ("why train an
  AI from scratch when you can download a degree?").

---

## Author
DecodeLabs — Artificial Intelligence Project 4, Batch 2026
