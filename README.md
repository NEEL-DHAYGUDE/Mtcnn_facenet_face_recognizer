---

# Smart Multi-Camera Face Recognition CCTV System

A real-time security system that performs face detection, face recognition, movement tracking, and simultaneous multi-camera analysis using MTCNN, FaceNet, cosine similarity, and threaded GPU-accelerated processing.

This application provides a live Tkinter-based monitoring dashboard with three simultaneous camera streams (webcam and IP cameras) and event logging for recognition, movement, and potential multi-camera anomalies.

---

## Features

### 1. Face Detection with MTCNN

MTCNN (Multi-task Cascaded Convolutional Network) is used for face detection because it:

* Performs robust detection across varying lighting conditions.
* Handles non-frontal faces, head tilts, partial visibility, and multiple faces in the frame.
* Outperforms traditional detectors such as Haar Cascades in accuracy and reliability.

### 2. Face Recognition with FaceNet

FaceNet (InceptionResnetV1) converts facial images into 128-dimensional embedding vectors.
This embedding-based approach allows recognition to remain stable even when:

* Lighting varies
* The angle of the face changes
* Facial hair, accessories, or expression changes occur
* The distance from the camera differs

FaceNet focuses on **identity-based vector representation**, making it significantly more robust than pixel-based comparison methods.

### 3. Cosine Similarity for Identity Matching

Cosine similarity is used to compare the newly extracted face embedding with stored embeddings.
It is preferred because:

* It measures the angle between vectors, not the magnitude.
* Recognition accuracy remains stable despite brightness or exposure differences.
* It outperforms Euclidean distance for deep-learning-based facial embeddings.

A threshold (e.g., 0.6) is used to determine whether the vectors represent the same identity.

### 4. Multi-Camera Threaded Processing

Each camera source runs in an independent Python thread, ensuring:

* High frame-rate processing
* Non-blocking UI updates
* Independent stream recovery and error handling
* Efficient use of GPU resources

This architecture allows simultaneous real-time analysis across three cameras.

### 5. Movement Tracking Across Cameras

The system maintains a record of the last camera in which each recognized person was seen.
If the same individual appears in a different camera, the system logs a movement event, enabling pathway tracking and behavioral analysis.

### 6. Simultaneous Multi-Camera Detection (Ambush Detection)

If the same person is detected in more than one camera within a one-second window, the system triggers an "ambush" or simultaneous detection alert.

This helps identify:

* Suspicious rapid movements
* Multi-angle visibility of the same person
* Potential anomalies in the monitored environment

### 7. Real-Time Tkinter Monitoring Dashboard

The application includes a live graphical interface that displays:

* Three camera video feeds
* Logs of detections, movements, warnings, and errors
* Camera connection status

---

## Directory Structure

```
project/
│
├── known_faces/
│    ├── Person1/
│    │     ├── image1.jpg
│    │     ├── image2.jpg
│    ├── Person2/
│          ├── image1.jpg
│
├── main.py
├── README.md
```

---

## How the System Works

1. All images in `known_faces/<person_name>/` are processed to generate FaceNet embeddings.
2. Three camera threads are initialized with independent detection and recognition loops.
3. MTCNN detects faces in each frame; FaceNet extracts embeddings.
4. Cosine similarity is used to match embeddings with the known database.
5. Events such as recognition, movement, and simultaneous detections are logged in real time.
6. The Tkinter UI continuously updates the camera feeds and log panel.

---

## Requirements

Install required packages:

```
pip install facenet-pytorch
pip install opencv-python
pip install torch torchvision
pip install numpy
pip install pillow
```

For GPU support, install CUDA-enabled PyTorch from the official PyTorch website:
[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

---

## Running the Application

```
python main.py
```

---

## Adding New Cameras

Modify the list in the script:

```python
caps_sources = [
    0,
    "http://<ip-address-1>:8080/video",
    "http://<ip-address-2>:8080/video"
]
```

---
