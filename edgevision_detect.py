
import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
from executorch.runtime import Runtime

# Command-line image input
parser = argparse.ArgumentParser(
    description="Run EdgeVision object detection on an image."
)
parser.add_argument(
    "image",
    nargs="?",
    default="bus.jpg",
    help="Path to the input image (default: bus.jpg)"
)
args = parser.parse_args()
IMAGE_PATH = Path(args.image)

# Configuration
MODEL_PATH = Path("yolo26n_executorch_model/model.pte")
IMG_SIZE = 640
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45

# COCO class names
NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",
    7: "truck"
}

VEHICLE_IDS = {1, 2, 3, 5, 6, 7}

# Load image
if not IMAGE_PATH.is_file():
    raise FileNotFoundError(f"Image file not found: {IMAGE_PATH}")

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError(f"Could not read image file: {IMAGE_PATH}")

h, w = image.shape[:2]

scale = min(IMG_SIZE / h, IMG_SIZE / w)
nw, nh = round(w * scale), round(h * scale)

resized = cv2.resize(image, (nw, nh))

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

# Load ExecuTorch model
runtime = Runtime.get()
program = runtime.load_program(MODEL_PATH)
forward = program.load_method("forward")

print("Running direct ExecuTorch inference...")

outputs = forward.execute((tensor,))
raw = outputs[0].detach().cpu().numpy()[0]

predictions = raw.T
detections = []

# Decode boxes and class scores
for prediction in predictions:
    cx, cy, bw, bh = prediction[:4]

    scores = prediction[4:]
    class_id = int(np.argmax(scores))
    confidence = float(scores[class_id])

    if confidence < CONF_THRESHOLD:
        continue

    x1 = cx - bw / 2
    y1 = cy - bh / 2
    x2 = cx + bw / 2
    y2 = cy + bh / 2

    detections.append({
        "box": [x1, y1, x2, y2],
        "class_id": class_id,
        "confidence": confidence
    })

# Class-wise Non-Maximum Suppression
final_detections = []

for class_id in set(d["class_id"] for d in detections):
    class_detections = [
        d for d in detections if d["class_id"] == class_id
    ]

    boxes = []
    scores = []

    for d in class_detections:
        x1, y1, x2, y2 = d["box"]
        boxes.append([
            int(x1), int(y1),
            int(x2 - x1), int(y2 - y1)
        ])
        scores.append(d["confidence"])

    indices = cv2.dnn.NMSBoxes(
        boxes, scores, CONF_THRESHOLD, NMS_THRESHOLD
    )

    if len(indices) > 0:
        for index in np.array(indices).flatten():
            final_detections.append(class_detections[index])

# Draw detections
person_count = 0
vehicle_count = 0

for detection in final_detections:
    class_id = detection["class_id"]

    if class_id not in NAMES:
        continue

    x1, y1, x2, y2 = detection["box"]

    x1 = int((x1 - left) / scale)
    x2 = int((x2 - left) / scale)
    y1 = int((y1 - top) / scale)
    y2 = int((y2 - top) / scale)

    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))

    name = NAMES[class_id]
    confidence = detection["confidence"]

    if class_id == 0:
        person_count += 1
    elif class_id in VEHICLE_IDS:
        vehicle_count += 1

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    label = f"{name} {confidence:.2f}"

    cv2.putText(
        image, label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (0, 255, 0), 2
    )

# Display counts
cv2.putText(
    image,
    f"People: {person_count} | Vehicles: {vehicle_count}",
    (15, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8, (0, 0, 255), 2
)

# Save result
output_path = Path("edgevision_result.jpg")
cv2.imwrite(str(output_path), image)

print("\nDETECTION RESULTS")
print("-----------------")
print("People:", person_count)
print("Vehicles:", vehicle_count)
print("Total detections:", len(final_detections))
print("Saved image:", output_path)

print("\nDirect ExecuTorch detection completed!")
