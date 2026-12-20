# EdgeVision AI

**Real-time Object Detection with YOLO26n and ExecuTorch**

EdgeVision AI is an edge-inference computer vision project that runs a YOLO26n model through the ExecuTorch runtime. It supports image-based object detection, live webcam detection, and direct inference testing.

This repository contains the Python inference scripts and model files. It is separate from the full EdgeVision dashboard and backend application.

## Features

- YOLO26n lightweight object detection.
- ExecuTorch runtime for exported `.pte` model inference.
- Image detection with bounding boxes and labels.
- Detection of 80 object classes from the COCO dataset.
- People and vehicle counting.
- Live webcam detection with FPS display.
- Direct inference testing.
- Local CPU-based inference.

## Supported Object Classes

The pretrained YOLO26n model supports **80 object classes** from the COCO dataset.

| Category | Classes |
|---|---|
| People | Person |
| Vehicles | Bicycle, Car, Motorcycle, Airplane, Bus, Train, Truck, Boat |
| Road Objects | Traffic Light, Fire Hydrant, Stop Sign, Parking Meter, Bench |
| Animals | Bird, Cat, Dog, Horse, Sheep, Cow, Elephant, Bear, Zebra, Giraffe |
| Accessories | Backpack, Umbrella, Handbag, Tie, Suitcase |
| Sports | Frisbee, Skis, Snowboard, Sports Ball, Kite, Baseball Bat, Baseball Glove, Skateboard, Surfboard, Tennis Racket |
| Kitchen & Food | Bottle, Wine Glass, Cup, Fork, Knife, Spoon, Bowl, Banana, Apple, Sandwich, Orange, Broccoli, Carrot, Hot Dog, Pizza, Donut, Cake |
| Furniture & Household | Chair, Couch, Potted Plant, Bed, Dining Table, Toilet, TV, Laptop, Mouse, Remote, Keyboard, Cell Phone, Microwave, Oven, Toaster, Sink, Refrigerator |
| Other Objects | Book, Clock, Vase, Scissors, Teddy Bear, Hair Drier, Toothbrush |

**Note:** These are the classes available in the pretrained COCO model. Actual detection depends on object visibility, image quality, and model performance.

## Project Structure

```text
EdgeVision-AI/
├── yolo26n.pt
├── yolo26n_executorch_model/
│   ├── metadata.yaml
│   └── model.pte
├── edgevision_detect.py
├── edgevision_webcam.py
├── direct_inference_test.py
├── requirements.txt
├── signal image.jpg
├── .gitignore
└── README.md
```

## Requirements

- Python 3.10+ recommended, subject to framework compatibility.
- NumPy
- OpenCV
- PyTorch
- ExecuTorch
- Webcam for live detection.

Install compatible PyTorch and ExecuTorch builds for your operating system and Python version using their official installation instructions.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/csrohithraj/EdgeVision-AI.git
cd EdgeVision-AI
```

### 2. Create a Virtual Environment

Windows CMD:

```cmd
python -m venv venv
```

Activate it:

```cmd
venv\Scripts\activate
```

### 3. Install Dependencies

Install compatible PyTorch and ExecuTorch builds first.

Then install:

```bash
pip install numpy opencv-python
```

## Running EdgeVision

Run commands from the repository root directory.

### 1. Direct ExecuTorch Inference Test

```bash
python direct_inference_test.py "signal image.jpg"
```

Checks whether the exported model loads and executes successfully.

### 2. Image Object Detection

```bash
python edgevision_detect.py "signal image.jpg"
```

The script:

- Loads the input image.
- Runs YOLO26n through ExecuTorch.
- Draws detection boxes and labels.
- Counts people and vehicles.
- Saves the result as `edgevision_result.jpg`.

**Note:** The default image filename is `bus.jpg`, which is not included in this repository. Supply an existing image path when running the script.

### 3. Live Webcam Detection

```bash
python edgevision_webcam.py
```

The webcam script:

- Opens camera index 0.
- Runs live object detection.
- Displays people and vehicle counts.
- Displays FPS.

Press **Q** in the detection window to stop.

## Sample Test Image

The following image is included in the repository and can be used to test object detection.

![Traffic image used for object detection](signal%20image.jpg)

## Model Files

| File | Description |
|---|---|
| `yolo26n.pt` | YOLO26n model checkpoint |
| `model.pte` | Exported ExecuTorch model |
| `metadata.yaml` | Model metadata |

## Technologies Used

- **Python** – Main programming language.
- **YOLO26n** – Object detection model.
- **ExecuTorch** – Edge inference runtime.
- **PyTorch** – Machine learning framework.
- **OpenCV** – Image and webcam processing.

## Troubleshooting

**Model not found:** Check that you are running commands from the repository root.

**Image not found:** Verify the image filename and path. Use quotes around filenames containing spaces.

**Runtime errors:** Check that PyTorch and ExecuTorch versions are compatible.

**Webcam not opening:** Check camera permissions and close other applications using the camera.

## Project Scope

This repository focuses on image and live webcam inference. It does not contain the separate EdgeVision web frontend, API backend, traffic-signal controller, or video-file detection workflow.

## Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics)
- [ExecuTorch](https://pytorch.org/executorch/)
- [PyTorch](https://pytorch.org/)

---

**EdgeVision AI** · Computer Vision · Edge AI · Python
