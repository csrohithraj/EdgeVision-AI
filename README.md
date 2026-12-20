# EdgeVision AI 🚦

### Real-Time Edge AI Object Detection using YOLO26n and ExecuTorch

EdgeVision AI is an Edge AI computer vision project
focused on real-time object detection and efficient
inference using lightweight deep learning models.

## 🚀 Features

- Image-based object detection
- Real-time webcam object detection
- YOLO26n object detection model
- ExecuTorch model export (.pte)
- Direct inference testing
- Edge AI deployment exploration

## 🛠️ Technologies

- Python
- YOLO26n
- Ultralytics
- PyTorch
- ExecuTorch
- OpenCV

## 📁 Project Structure

EdgeVision-AI/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── direct_inference_test.py
├── edgevision_detect.py
├── edgevision_webcam.py
│
├── yolo26n.pt
│
└── yolo26n_executorch_model/
    ├── metadata.yaml
    └── model.pte

## 🎯 Project Objective

To explore efficient AI-powered object detection
and edge inference, bringing computer vision
closer to real-world applications.

## 🧠 Edge AI

The project includes an exported ExecuTorch
model for exploring on-device inference.

## 💻 Applications

- Smart surveillance
- Traffic monitoring
- Object detection
- Intelligent monitoring systems
- Edge computing

## 👨‍💻 Developer

Rohith Raj C S

ECE Student | Embedded Systems | AI | IoT

GitHub: https://github.com/csrohithraj

---

⭐ If you find this project interesting,
consider giving the repository a star!


## Running the Project

### Requirements
- Python
- PyTorch
- ExecuTorch
- OpenCV
- NumPy

### Model Files
The exported ExecuTorch model is stored in:

`yolo26n_executorch_model/model.pte`

### Image Detection
The image detection scripts expect an image named `bus.jpg` in the project root.

Add your own test image and name it `bus.jpg` before running those scripts.

### Webcam Detection
Connect a webcam and run:

`python edgevision_webcam.py`

The webcam script uses camera index 0 by default.

