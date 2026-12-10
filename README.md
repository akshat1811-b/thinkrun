# ThinkRun | Computer Vision-Based Delivery Verification

**An exploration of computer vision and OCR techniques for automated carton identification, counting, and last-mile delivery verification.**

---

## Overview

This is a computer vision-based project focused on automating carton identification and verification in last-mile delivery operations.

The project explores object detection, image processing, and Optical Character Recognition (OCR) to identify delivery cartons, extract product-related information, and support automated verification against expected delivery items.

The development is divided into two major phases: initial experimentation with generic carton detection and counting, followed by a more application-oriented approach involving actual Japanese delivery cartons.

The broader objective is to reduce manual verification efforts, improve operational accuracy, and develop a reliable image-based delivery verification system.

## Development Phases

### 1. Generic Carton Detection and Counting

The initial phase focused on experimenting with object detection models to identify and count generic cardboard cartons.

**Key components:**
- YOLO-based object detection.
- Experimentation with multiple carton datasets and model versions.
- Image-based carton identification.
- Carton counting using detection outputs.
- Webcam-based real-time detection experiments.

**Technologies:** Python, YOLO, OpenCV, PyTorch.

### 2. Japanese Carton Detection and Identification

The second phase focuses on actual Japanese delivery cartons, with an emphasis on extracting product information and supporting delivery verification.

**Key components:**
- Experimentation with carton detection on Japanese delivery carton images.
- Image processing and carton identification.
- OCR-based text extraction using EasyOCR.
- Extraction of six-digit product identification codes.
- Mapping extracted codes to product names using a database.
- Keyword-based identification for products without standard identification codes.
- Exploration of automated carton verification workflows.

This phase shifts the focus from generic object detection towards a practical delivery verification application.

## System Workflow

The intended end-to-end workflow consists of the following stages:

1. **Image Capture:** Delivery personnel capture images of cartons loaded onto a delivery cart.
2. **Image Processing:** Captured images are processed to extract relevant visual information.
3. **Carton Detection:** Object detection techniques are used to identify and count visible cartons.
4. **SKU Extraction:** OCR is used to extract product identification codes from carton labels.
5. **Product Identification:** Extracted codes are mapped to their corresponding product information.
6. **Order Verification:** Identified products and quantities are compared against the expected delivery details.
7. **Result Generation:** Verification results can be communicated to the application for further action.

## Supported Cart Configurations

The current prototype focuses on two delivery cart configurations:

| Configuration | Description |
|---|---|
| C1 | Small, hand-driven delivery cart |
| C2 | Large, single-layer delivery cart |

Multi-layer cart configurations are currently outside the scope of the prototype due to additional detection and identification challenges.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| YOLO | Object detection |
| PyTorch | Deep learning framework |
| OpenCV | Image processing |
| EasyOCR | Text and SKU extraction |
| FastAPI | Backend API development |

## Repository Structure

```text
thinkrun/
│
├── carton detection prototype/
│   ├── carton_datasetv1/
│   ├── carton_datasetv2/
│   ├── carton_datasetv3/
│   ├── carton_datasetv4/
│   ├── fruits_dataset/
│   ├── resources/
│   ├── v5/
│   ├── new.ipynb
│   ├── Untitled.ipynb
│   └── webcam.py
│
├── Japan delivery prototype/
│   ├── cartons_dataset/
│   ├── database/
│   ├── images/
│   ├── runs/
│   ├── main_c1_c2.py
│   ├── test_detector.py
│   └── train_cartons_detector.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

*Note: Dataset and generated-output directories may be excluded from the published repository. The structure above describes the development organisation.*

## Project Objectives

- Explore reliable carton detection and counting using computer vision.
- Experiment with object detection models on different carton datasets.
- Extract product identification information from Japanese carton labels.
- Associate extracted SKU codes with product information.
- Develop an image-based carton verification workflow.
- Explore the integration of computer vision models with backend applications.
- Reduce dependence on manual carton identification during final delivery.

## Project Status

**Status: Prototype Development and Experimentation**

The project includes initial generic carton detection experiments and a second development phase focused on Japanese delivery cartons.

Further work involves improving detection reliability, handling different carton arrangements, and integrating the identification pipeline into a complete delivery verification workflow.

<img width="1600" height="1200" alt="WhatsApp Image 2026-12-10 at 1 42 04 PM" src="https://github.com/user-attachments/assets/939b2c96-9f3d-4a1c-98de-aff90571903c" />
<img width="1600" height="1200" alt="WhatsApp Image 2026-12-10 at 1 42 04 PM (1)" src="https://github.com/user-attachments/assets/0dec72e7-4410-4403-9ded-c6833cd78bd6" />



## Future Scope

- Improving carton detection accuracy under varying lighting and orientation conditions.
- More robust identification of partially visible and overlapping cartons.
- Improving OCR performance on different carton labels.
- Integrating detection and SKU identification into a unified pipeline.
- Backend and mobile application integration.
- Automated comparison of detected items against expected delivery quantities.

## Technologies and Concepts Explored

`Computer Vision` · `Object Detection` · `YOLO` · `OpenCV` · `PyTorch` · `OCR` · `EasyOCR` · `Python` · `FastAPI`

---

*ThinkRun is an ongoing development project. This repository contains the implementation and experimentation components that are authorised for sharing. Proprietary client data, confidential datasets, and private delivery information are not included.*
