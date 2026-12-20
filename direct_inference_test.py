
import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
from executorch.runtime import Runtime

# Command-line image input
parser = argparse.ArgumentParser(
    description="Test direct ExecuTorch inference on an image."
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
IMAGE_SIZE = 640

# Load image
if not IMAGE_PATH.is_file():
    raise FileNotFoundError(f"Image file not found: {IMAGE_PATH}")

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError(f"Could not read image file: {IMAGE_PATH}")

original_height, original_width = image.shape[:2]

# Resize while preserving aspect ratio
scale = min(
    IMAGE_SIZE / original_height,
    IMAGE_SIZE / original_width
)

new_width = round(original_width * scale)
new_height = round(original_height * scale)

resized = cv2.resize(image, (new_width, new_height))

# Add padding to make a 640x640 image
pad_width = IMAGE_SIZE - new_width
pad_height = IMAGE_SIZE - new_height

left = pad_width // 2
right = pad_width - left
top = pad_height // 2
bottom = pad_height - top

padded = cv2.copyMakeBorder(
    resized,
    top, bottom, left, right,
    cv2.BORDER_CONSTANT,
    value=(114, 114, 114)
)

# BGR to RGB, HWC to CHW, normalize to 0-1
rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
rgb = np.ascontiguousarray(rgb.transpose(2, 0, 1))

input_tensor = torch.from_numpy(rgb).float()
input_tensor = (input_tensor / 255.0).unsqueeze(0)

print("Input image:", IMAGE_PATH)
print("Input tensor shape:", input_tensor.shape)

# Load model directly through ExecuTorch
runtime = Runtime.get()
program = runtime.load_program(MODEL_PATH)
forward = program.load_method("forward")

print("Running direct ExecuTorch inference...")

# Execute model
outputs = forward.execute((input_tensor,))

print("\nINFERENCE SUCCESSFUL!")

for index, output in enumerate(outputs):
    print(f"\nOutput {index}:")
    print("Shape:", output.shape)
    print("Data type:", output.dtype)
    print("Minimum:", output.min().item())
    print("Maximum:", output.max().item())

print("\nDirect ExecuTorch inference test completed.")
