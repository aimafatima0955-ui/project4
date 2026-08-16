"""
================================================================
 DecodeLabs - AI Project 4: Image or Text Recognition (Basic)
 PATH 2: Object Detection with MobileNet-SSD
================================================================

Objective: Identify and locate physical entities in raw visual data
using a pre-trained deep learning model (Transfer Learning).

The Backbone : MobileNet v3 (depthwise separable convolutions,
               optimized for real-time inference on edge devices)
Step 1       : Blob Construction (cv2.dnn.blobFromImage) - mean
               subtraction + scale to the required 300x300 input.
Step 2       : Single Shot Detection - one forward pass returns all
               bounding boxes + class probabilities (Softmax).
Step 3       : 80% Confidence Gate - drop any detection below the
               minimum validated confidence standard.

Deliverable: A fully functioning recognition pipeline that proves
the machine can see objects with validated confidence.
"""

import cv2
import numpy as np

CONFIDENCE_THRESHOLD = 0.80  # the absolute minimum standard (80%)

PROTOTXT = "models/deploy.prototxt"
MODEL = "models/mobilenet_iter_73000.caffemodel"

# The 21 classes MobileNet-SSD (VOC-trained) was built to recognize
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor"
]

# Fixed color per class for consistent bounding-box drawing
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(CLASSES), 3), dtype="uint8")


def load_model():
    net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
    return net


# ----------------------------------------------------------------
# STEP 1: Blob Construction
# Performs mean subtraction and scales the image to the required
# 300x300 network input dimensions.
# ----------------------------------------------------------------
def build_blob(image):
    blob = cv2.dnn.blobFromImage(
        image, scalefactor=0.007843, size=(300, 300),
        mean=(127.5, 127.5, 127.5), swapRB=False, crop=False
    )
    return blob


# ----------------------------------------------------------------
# STEP 2: Single Shot Detection (forward pass)
# The network outputs normalized spatial coordinates, not an image.
# ----------------------------------------------------------------
def run_detection(net, blob):
    net.setInput(blob)
    detections = net.forward()
    return detections


# ----------------------------------------------------------------
# STEP 3: Coordinate Scaling + 80% Confidence Gate
# Translates normalized (0-1) coordinates into actual pixel
# bounding boxes, and applies the mandatory confidence filter.
# ----------------------------------------------------------------
def process_detections(detections, image_shape):
    (h, w) = image_shape[:2]
    accepted, rejected = [], []

    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        class_id = int(detections[0, 0, i, 1])
        label = CLASSES[class_id] if class_id < len(CLASSES) else "unknown"

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        entry = {
            "label": label,
            "confidence": confidence,
            "box": (startX, startY, endX, endY),
        }

        # --- THE 80% GATE (the IF statement from the slides) ---
        if confidence >= CONFIDENCE_THRESHOLD:
            accepted.append(entry)
        else:
            rejected.append(entry)

    return accepted, rejected


def draw_boxes(image, detections_list):
    output = image.copy()
    for det in detections_list:
        (startX, startY, endX, endY) = det["box"]
        label = det["label"]
        conf = det["confidence"]
        class_id = CLASSES.index(label) if label in CLASSES else 0
        color = [int(c) for c in COLORS[class_id]]

        cv2.rectangle(output, (startX, startY), (endX, endY), color, 2)
        text = f"{label}: {conf * 100:.1f}%"
        y = startY - 10 if startY - 10 > 10 else startY + 20
        cv2.putText(output, text, (startX, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return output


# ----------------------------------------------------------------
# FULL PIPELINE
# ----------------------------------------------------------------
def process_image(image_path, output_path="detection_output.png"):
    print(f"\n{'=' * 60}")
    print(f" Processing: {image_path}")
    print(f"{'=' * 60}")

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    print("[1/3] Loading MobileNet-SSD (transfer-learned backbone)...")
    net = load_model()

    print("[2/3] Building 300x300 blob and running single-shot detection...")
    blob = build_blob(image)
    detections = run_detection(net, blob)

    accepted, rejected = process_detections(detections, image.shape)
    print(f"[3/3] Detection complete. {len(accepted)} object(s) passed the "
          f"{int(CONFIDENCE_THRESHOLD * 100)}% confidence gate "
          f"({len(rejected)} dropped).")

    output_image = draw_boxes(image, accepted)
    cv2.imwrite(output_path, output_image)
    print(f"\nAnnotated image saved to: {output_path}")

    return accepted, rejected


def display_results(accepted, rejected):
    print("\n--- ACCEPTED DETECTIONS (>= 80% confidence) ---")
    if accepted:
        for det in accepted:
            print(f'  {det["label"]:<12} confidence: {det["confidence"]*100:.1f}%  '
                  f'box: {det["box"]}')
    else:
        print("  (none passed the confidence gate)")

    if rejected:
        print(f"\n--- DROPPED (below 80% confidence) ---")
        for det in rejected[:5]:  # show a few representative rejections
            print(f'  {det["label"]:<12} confidence: {det["confidence"]*100:.1f}%  [REJECTED]')
        if len(rejected) > 5:
            print(f"  ... and {len(rejected) - 5} more low-confidence detections dropped.")


# ----------------------------------------------------------------
# ENTRY POINT
# ----------------------------------------------------------------
if __name__ == "__main__":
    import sys

    image_path = sys.argv[1] if len(sys.argv) > 1 else "sample_object.jpg"
    accepted, rejected = process_image(image_path)
    display_results(accepted, rejected)
