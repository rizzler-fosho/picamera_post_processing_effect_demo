import cv2
import os
import time
import numpy as np
from ultralytics import YOLO

output_dir = "captures"
os.makedirs(output_dir, exist_ok=True)

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open camera")


# ── Effects ──────────────────────────────────────────────────────────────────

def fx_none(img):
    return img

def fx_grayscale(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def fx_sepia(img):
    kernel = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]])
    return np.clip(img @ kernel.T, 0, 255).astype(np.uint8)

def fx_blur(img):
    return cv2.GaussianBlur(img, (21, 21), 0)

def fx_sharpen(img):
    kernel = np.array([[ 0, -1,  0],
                       [-1,  5, -1],
                       [ 0, -1,  0]])
    return cv2.filter2D(img, -1, kernel)

def fx_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img, 0.6, edges_bgr, 0.8, 0)

def fx_cartoon(img):
    # Smooth color regions, then overlay hard edges
    color = cv2.bilateralFilter(img, 9, 250, 250)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(gray, 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 2)
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_and(color, edges_bgr)

def fx_night_vision(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bright = cv2.convertScaleAbs(gray, alpha=1.4, beta=30)
    noise = np.random.randint(0, 20, bright.shape, dtype=np.uint8)
    bright = cv2.add(bright, noise)
    green = np.zeros_like(img)
    green[:, :, 1] = bright          # G channel only
    return green

def fx_vignette(img):
    h, w = img.shape[:2]
    X = cv2.getGaussianKernel(w, w * 0.5)
    Y = cv2.getGaussianKernel(h, h * 0.5)
    mask = (Y @ X.T)
    mask = (mask / mask.max()).astype(np.float32)
    out = img.astype(np.float32)
    for c in range(3):
        out[:, :, c] *= mask
    return out.astype(np.uint8)

def fx_warm(img):
    b, g, r = cv2.split(img.astype(np.float32))
    r = np.clip(r * 1.15, 0, 255)
    g = np.clip(g * 1.05, 0, 255)
    b = np.clip(b * 0.85, 0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)

def fx_cool(img):
    b, g, r = cv2.split(img.astype(np.float32))
    r = np.clip(r * 0.85, 0, 255)
    g = np.clip(g * 1.02, 0, 255)
    b = np.clip(b * 1.2,  0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)

def fx_chromatic(img):
    h, w = img.shape[:2]
    shift = max(2, w // 150)
    b, g, r = cv2.split(img)
    M_r = np.float32([[1, 0,  shift], [0, 1, 0]])
    M_b = np.float32([[1, 0, -shift], [0, 1, 0]])
    r = cv2.warpAffine(r, M_r, (w, h))
    b = cv2.warpAffine(b, M_b, (w, h))
    return cv2.merge([b, g, r])

def fx_pixelate(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 12, h // 12), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

def fx_invert(img):
    return cv2.bitwise_not(img)


EFFECTS = [
    ("Original",           fx_none),
    ("Grayscale",          fx_grayscale),
    ("Sepia",              fx_sepia),
    ("Blur",               fx_blur),
    ("Sharpen",            fx_sharpen),
    ("Edge Overlay",       fx_edges),
    ("Cartoon",            fx_cartoon),
    ("Night Vision",       fx_night_vision),
    ("Vignette",           fx_vignette),
    ("Warm",               fx_warm),
    ("Cool",               fx_cool),
    ("Chromatic Aberr.",   fx_chromatic),
    ("Pixelate",           fx_pixelate),
    ("Invert",             fx_invert),
]


def draw_hud(img, effect_index):
    name = EFFECTS[effect_index][0]
    total = len(EFFECTS)
    label = f"[{effect_index + 1}/{total}]  {name}  ( < > to switch )"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    pad = 8
    cv2.rectangle(img, (8, 8), (8 + tw + pad * 2, 8 + th + pad * 2), (0, 0, 0), -1)
    cv2.putText(img, label, (8 + pad, 8 + pad + th),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 1, cv2.LINE_AA)


# ── Main loop ─────────────────────────────────────────────────────────────────

effect_idx = 0
print("Controls:  < / >  cycle effects  |  SPACE  save  |  Q  quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    annotated = results[0].plot()

    processed = EFFECTS[effect_idx][1](annotated)
    draw_hud(processed, effect_idx)

    cv2.imshow("Camera - YOLO + FX", processed)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord(" "):
        filename = os.path.join(output_dir, f"capture_{int(time.time())}.jpg")
        cv2.imwrite(filename, processed)
        print(f"Saved: {filename}")
    elif key == ord(",") or key == 81:   # < or left arrow
        effect_idx = (effect_idx - 1) % len(EFFECTS)
    elif key == ord(".") or key == 83:   # > or right arrow
        effect_idx = (effect_idx + 1) % len(EFFECTS)
    elif ord("1") <= key <= ord("9"):
        idx = key - ord("1")
        if idx < len(EFFECTS):
            effect_idx = idx

cap.release()
cv2.destroyAllWindows()
