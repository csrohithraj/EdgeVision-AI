
import cv2
import torch
import numpy as np
import time
from pathlib import Path
from executorch.runtime import Runtime

# ---------------- CONFIGURATION ----------------

MODEL_PATH = Path("yolo26n_executorch_model/model.pte")
IMG_SIZE = 640
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45

NAMES = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    6: "Train",
    7: "Truck"
}

VEHICLE_IDS = {1, 2, 3, 5, 6, 7}

# ---------------- LOAD MODEL ----------------

print("Loading ExecuTorch model...")

runtime = Runtime.get()
program = runtime.load_program(MODEL_PATH)
forward = program.load_method("forward")

print("Model loaded successfully!")

# ---------------- DETECTION FUNCTION ----------------

def detect(frame):

    h, w = frame.shape[:2]

    # Letterbox preprocessing
    scale = min(IMG_SIZE / h, IMG_SIZE / w)

    nw = round(w * scale)
    nh = round(h * scale)

    resized = cv2.resize(frame, (nw, nh))

    left = (IMG_SIZE - nw) // 2
    top = (IMG_SIZE - nh) // 2

    padded = cv2.copyMakeBorder(
        resized,
        top, IMG_SIZE - nh - top,
        left, IMG_SIZE - nw - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb.transpose(2, 0, 1))

    tensor = torch.from_numpy(rgb).float().unsqueeze(0) / 255.0

    # Direct ExecuTorch inference
    outputs = forward.execute((tensor,))
    raw = outputs[0].detach().cpu().numpy()[0]

    predictions = raw.T
    detections = []

    # Decode predictions
    for prediction in predictions:

        cx, cy, bw, bh = prediction[:4]

        scores = prediction[4:]
        class_id = int(np.argmax(scores))
        confidence = float(scores[class_id])

        if confidence < CONF_THRESHOLD:
            continue

        detections.append({
            "box": [
                cx - bw / 2,
                cy - bh / 2,
                cx + bw / 2,
                cy + bh / 2
            ],
            "class_id": class_id,
            "confidence": confidence
        })

    # Class-wise NMS
    final_detections = []

    for class_id in set(d["class_id"] for d in detections):

        items = [
            d for d in detections
            if d["class_id"] == class_id
        ]

        boxes = []
        scores = []

        for d in items:
            x1, y1, x2, y2 = d["box"]

            boxes.append([
                int(x1), int(y1),
                int(x2 - x1), int(y2 - y1)
            ])

            scores.append(d["confidence"])

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            CONF_THRESHOLD,
            NMS_THRESHOLD
        )

        if len(indices) > 0:
            for i in np.array(indices).flatten():
                final_detections.append(items[i])

    # Draw results
    people = 0
    vehicles = 0

    for d in final_detections:

        class_id = d["class_id"]

        if class_id not in NAMES:
            continue

        x1, y1, x2, y2 = d["box"]

        # Convert coordinates to original frame
        x1 = int((x1 - left) / scale)
        x2 = int((x2 - left) / scale)
        y1 = int((y1 - top) / scale)
        y2 = int((y2 - top) / scale)

        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))

        if class_id == 0:
            people += 1
        elif class_id in VEHICLE_IDS:
            vehicles += 1

        label = f"{NAMES[class_id]} {d['confidence']:.2f}"

        cv2.rectangle(
            frame, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            frame, label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 0), 2
        )

    return frame, people, vehicles

# ---------------- START WEBCAM ----------------

print("Opening webcam...")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Cannot open webcam. Check camera permissions or try camera index 1."
    )

print("Webcam started!")
print("Press Q to quit.")

previous_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read webcam frame.")
        break

    # Run detection
    frame, people, vehicles = detect(frame)

    # Calculate FPS
    current_time = time.time()
    fps = 1 / max(current_time - previous_time, 0.001)
    previous_time = current_time

    # Display information
    cv2.rectangle(frame, (10, 10), (370, 105), (30, 30, 30), -1)

    cv2.putText(
        frame, "EDGEVISION LIVE",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 255), 2
    )

    cv2.putText(
        frame, f"People: {people} | Vehicles: {vehicles}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (0, 255, 0), 2
    )

    cv2.putText(
        frame, f"FPS: {fps:.1f}",
        (20, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (255, 255, 255), 1
    )

    cv2.imshow("EdgeVision - Live Detection", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()

print("EdgeVision webcam stopped.")
