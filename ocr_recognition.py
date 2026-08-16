"""
================================================================
 DecodeLabs - AI Project 4: Image or Text Recognition (Basic)
 PATH 1: Optical Character Recognition (OCR)
================================================================

Objective: Engineer a Python script capable of ingesting raw visual
data and extracting accurate, machine-readable intelligence.

Toolkit : pytesseract (Google's OCR engine)
Pipeline: Grayscale -> Gaussian Blur -> Adaptive Thresholding (Otsu)
          -> Deskewing -> OCR -> 80% Confidence Gate -> Display

Deliverable: A fully functioning recognition pipeline that proves
the machine can read text with validated confidence.
"""

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

# The absolute minimum confidence standard for Project 4 (per spec)
CONFIDENCE_THRESHOLD = 80


# ----------------------------------------------------------------
# STEP 1: Grayscale Conversion
# Collapses the 3D RGB matrix into a 1D intensity matrix, removing
# distracting color data.
# ----------------------------------------------------------------
def to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ----------------------------------------------------------------
# STEP 2: Gaussian Blur
# Smooths the image to eliminate micro-imperfections and artifact
# noise before thresholding.
# ----------------------------------------------------------------
def apply_blur(gray_image, kernel_size=(5, 5)):
    return cv2.GaussianBlur(gray_image, kernel_size, 0)


# ----------------------------------------------------------------
# STEP 3: Adaptive Thresholding (Otsu's Method)
# Forces every pixel to a binary decision (pure black-and-white)
# for perfect contrast on character contours.
#   IF pixel_intensity >= cutoff  -> 255 (white)
#   IF pixel_intensity <  cutoff  -> 0   (black)
# ----------------------------------------------------------------
def apply_threshold(blurred_image):
    cutoff, binary = cv2.threshold(
        blurred_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary, cutoff


# ----------------------------------------------------------------
# STEP 4: Deskewing
# Calculates rotation angle of tilted text and snaps it back to a
# perfect horizontal baseline.
# ----------------------------------------------------------------
def deskew(binary_image):
    coords = np.column_stack(np.where(binary_image > 0))
    if len(coords) < 10:
        return binary_image, 0.0

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = binary_image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        binary_image, M, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated, angle


# ----------------------------------------------------------------
# STEP 5: OCR Extraction + Confidence Gate
# Runs pytesseract, reads word-level confidence scores, and applies
# the mandatory 80% Confidence Gate (the "IF Statement" from the
# slides) to drop unreliable detections.
# ----------------------------------------------------------------
def run_ocr(processed_image, psm=6):
    config = f"--psm {psm}"
    data = pytesseract.image_to_data(
        processed_image, config=config, output_type=Output.DICT
    )

    accepted, rejected = [], []
    for i in range(len(data["text"])):
        word = data["text"][i].strip()
        conf = float(data["conf"][i])
        if not word:
            continue
        if conf >= CONFIDENCE_THRESHOLD:
            accepted.append((word, conf))
        else:
            rejected.append((word, conf))
    return accepted, rejected


# ----------------------------------------------------------------
# FULL PIPELINE
# ----------------------------------------------------------------
def process_image(image_path, psm=6, save_debug=True):
    print(f"\n{'=' * 60}")
    print(f" Processing: {image_path}")
    print(f"{'=' * 60}")

    original = cv2.imread(image_path)
    if original is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    # Step 1: Grayscale
    gray = to_grayscale(original)
    print("[1/5] Grayscale conversion complete.")

    # Step 2: Blur
    blurred = apply_blur(gray)
    print("[2/5] Gaussian blur applied (noise reduction).")

    # Step 3: Adaptive threshold (Otsu)
    binary, cutoff = apply_threshold(blurred)
    print(f"[3/5] Adaptive thresholding complete (Otsu cutoff = {cutoff:.1f}).")

    # Step 4: Deskew
    deskewed, angle = deskew(binary)
    print(f"[4/5] Deskewing complete (rotation corrected: {angle:.2f} deg).")

    if save_debug:
        cv2.imwrite("debug_1_grayscale.png", gray)
        cv2.imwrite("debug_2_blurred.png", blurred)
        cv2.imwrite("debug_3_threshold.png", binary)
        cv2.imwrite("debug_4_deskewed.png", deskewed)

    # Step 5: OCR + Confidence Gate
    accepted, rejected = run_ocr(deskewed, psm=psm)
    print(f"[5/5] OCR complete. {len(accepted)} word(s) passed the "
          f"{CONFIDENCE_THRESHOLD}% confidence gate "
          f"({len(rejected)} dropped).")

    return accepted, rejected, deskewed


def display_results(accepted, rejected):
    print("\n--- ACCEPTED (>= 80% confidence) ---")
    if accepted:
        for word, conf in accepted:
            print(f'  "{word}"  ->  confidence: {conf:.1f}%')
        full_text = " ".join(w for w, c in accepted)
        print(f"\nReconstructed text:\n  {full_text}")
    else:
        print("  (none passed the confidence gate)")

    if rejected:
        print(f"\n--- DROPPED (below {CONFIDENCE_THRESHOLD}% confidence) ---")
        for word, conf in rejected:
            print(f'  "{word}"  ->  confidence: {conf:.1f}%  [REJECTED]')


# ----------------------------------------------------------------
# ENTRY POINT
# ----------------------------------------------------------------
if __name__ == "__main__":
    import sys

    image_path = sys.argv[1] if len(sys.argv) > 1 else "sample_invoice_raw.png"
    accepted, rejected, _ = process_image(image_path, psm=6)
    display_results(accepted, rejected)
