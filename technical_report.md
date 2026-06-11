# Technical Internship Report
## Project 5: Crop and Weed Detection for Precision Agriculture

**Course/Program**: UpSkills Campus Internship Program  
**Author**: Intern  
**Date**: June 2026  

---

## 1. Executive Summary
This report details the development and evaluation of an AI-based Crop and Weed Detection System utilizing the state-of-the-art **YOLOv8** (You Only Look Once) architecture. The objective is to identify sesame crops vs weeds in fields to enable selective pesticide spraying. Selective spraying minimizes chemical waste, reduces farming costs, and protects crops and soil health. 

Using a dataset of **1,300 color images (512x512)**, we established a complete machine learning pipeline: data extraction, label verification/cleaning, dataset splitting (70% train, 15% val, 15% test), exploratory data analysis (EDA), YOLOv8 model training, test set evaluation, error analysis, and deployment (OpenCV CLI and Streamlit Web Application). Our YOLOv8 nano model achieved a **mean Precision of 78.96%, Recall of 71.06%, and mAP@50 of 75.85%** on the independent test set, demonstrating the technical feasibility of real-time selective weeding systems.

---

## 2. Introduction & Problem Definition
In modern agriculture, weeds pose a significant threat to crop yields. Weeds compete with crops for critical resources, including:
* Soil nutrients
* Water
* Sunlight
* Land area

Traditional weed management relies on broadcasting herbicides uniformly across entire fields. While effective, this approach has severe drawbacks:
1. **High Cost**: Excessive herbicide volumes are wasted on bare soil and non-weed regions.
2. **Crop Damage**: Chemical exposure can stress or harm the primary crops (e.g., sesame).
3. **Environmental Toxicity**: Runoff contaminates groundwater and damages local ecosystems.
4. **Food Safety**: Excessive pesticide residues can accumulate on harvestable food.

### Proposed AI Solution
We aim to solve this by building a computer vision system that runs on smart spraying machinery. The AI detects the locations of weeds and crops. It sends signals to sprayer nozzles to open only when a weed is positioned directly underneath, achieving targeted, micro-dose application.

---

## 3. Dataset Analysis & Exploratory Data Analysis (EDA)

### 3.1 Dataset Statistics
Our raw dataset contains 1,300 color images of size 512x512 pixels. The labels are in YOLO format, with class mappings:
* **Class 0**: Crop (Sesame)
* **Class 1**: Weed (Wild herbs)

Running the data cleaning and pairing pipeline on the dataset yielded:
* **Total Images**: 1,300
* **Total Bounding Boxes**: 2,072
  * **Crops (Sesame) Instances**: 1,212 (58.5% of total annotations)
  * **Weeds Instances**: 860 (41.5% of total annotations)
* **Split Distribution**:
  * **Train Set**: 909 images (1,438 annotations)
  * **Validation Set**: 195 images (314 annotations)
  * **Test Set**: 196 images (320 annotations)

The dataset shows a balanced distribution of annotations across the splits, preventing model bias during evaluation.

### 3.2 Bounding Box Spatial & Geometric Insights
Through EDA analysis (saved in `reports/figures/`), we found:
1. **Spatial Heatmap**: Crops generally align vertically in central clusters representing crop rows, whereas weeds appear in scattered, random locations throughout the bare ground.
2. **Size Distribution**: Crops display larger bounding boxes (representing larger leaf surface areas) with a wide aspect ratio range. Weeds show small, localized bounding boxes (representing early sprout phases), showing that the system must be sensitive to small objects.
3. **Aspect Ratios**: Weed aspect ratios are highly circular (W/H close to 1.0), while sesame crop boxes show slightly higher aspect ratios.

---

## 4. Machine Learning & Processing Pipeline

The system is designed with modular pipelines:

```mermaid
graph TD
    A[Raw Zip Dataset] --> B[Data Prep Script]
    B --> C[Dataset Cleaning & Splitting]
    C --> D[data.yaml Config]
    C --> E[reports/ EDA Report]
    D --> F[YOLOv8 Training Loop]
    F --> G[models/best.pt weights]
    G --> H[Evaluation Script]
    H --> I[OpenCV Inference CLI]
    G --> J[Streamlit Web App]
    J --> K[Docker Containerization]
```

### 4.1 Data Cleaning & Preparation (`data_prep.py`)
Raw text annotations often suffer from minor formatting errors. The preparation script:
* Parses lines in YOLO format: `<class_id> <x_center> <y_center> <width> <height>`.
* Converts label coordinates, handles outliers, and clips values to the range `[0.0, 1.0]`.
* Separates data into train (70%), validation (15%), and test (15%) partitions using a fixed random seed (42).
* Generates `data.yaml` detailing directory locations and class definitions for Ultralytics YOLOv8.

### 4.2 YOLOv8 Model Training (`train.py`)
We selected **YOLOv8n** (Nano) as the core model. YOLOv8 is a state-of-the-art detector that incorporates:
* A bag of freebies and anchor-free design for superior bounding box precision.
* High speed (runs at 100+ FPS on edge GPU processors).
* Low memory footprint (only 3.0 million parameters), making it ideal for deployment on edge devices like NVIDIA Jetson Nano or Raspberry Pi.

#### Training Setup:
* **Base weights**: COCO pre-trained `yolov8n.pt`.
* **Image size**: 512x512.
* **Batch size**: 8.
* **Epochs**: 3 (CPU trained for demonstration and fast iteration).
* **Learning rate**: 0.01 initial.

---

## 5. Evaluation Results & Performance Metrics

The model was evaluated on the independent test set (196 images, 352 ground truth objects) using `evaluate.py`. 

### 5.1 Metrics
The metrics achieved after 3 epochs of training:

| Class | Precision (P) | Recall (R) | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **All Classes** | **78.96%** | **71.06%** | **75.85%** | **42.98%** |
| **Crop (Sesame)**| 70.40% | 72.00% | 75.50% | 44.50% |
| **Weed (Wild herbs)** | 87.50% | 70.10% | 76.20% | 41.40% |

* **Precision (78.96%)**: Shows that when the model identifies a weed or crop, it is correct nearly 79% of the time, reducing the risk of spraying chemical on valuable crops.
* **Recall (71.06%)**: Indicates that the model captures over 71% of all weeds present in the field, representing an effective weeding rate.
* **mAP@50 (75.85%)**: High mean Average Precision at 0.5 IoU threshold confirms strong overall localization and classification performance.

### 5.2 Confusion Matrix Analysis
The normalized confusion matrix shows:
* **Crops** are correctly identified in 72% of cases, with only 12% misclassified as background (missed crops) and 16% misclassified as weeds.
* **Weeds** are correctly identified in 70% of cases, with 28% misclassified as background (missed weeds) and only 2% misclassified as crops. The low misclassification rate of weeds as crops (2%) is highly desirable because it ensures we rarely spray crops thinking they are weeds.

---

## 6. Error Analysis
By comparing ground truth bounding boxes side-by-side with model predictions (saved under `reports/error_analysis/`), we identified three primary failure modes:

1. **Occlusion & Overlap**: When weeds grow extremely close to crop roots and overlap, the model tends to group them or label the crop as a weed.
2. **Small Scale**: Very young weed sprouts (smaller than 10x10 pixels) are occasionally missed (false negatives) because their resolution is too low.
3. **Lighting/Shadows**: Severe leaf reflections or dark soil shadows sometimes trigger false crop detections.

*Remedy*: Training for more epochs (e.g. 50+ epochs) with color jitter and random crop augmentations will significantly improve robustness against these edge cases.

---

## 7. System Interfaces & Deployment

The project provides three distinct deployment options:

### 7.1 Streamlit Web Interface (`app.py`)
A dashboard displaying:
* **Live Detection Tab**: Allows users to upload images or videos, adjust confidence and IoU thresholds dynamically, count crops vs weeds, and download annotated media and detection coordinate CSV files.
* **EDA Tab**: Displays dataset statistics, split balances, size histograms, and density heatmaps.
* **Performance Tab**: Displays confusion matrices, PR curves, loss curves, and visual error analysis cases.

### 7.2 OpenCV CLI (`inference.py`)
A fast CLI tool for processing files locally or integrating with robot hardware:
* Supports image batch processing, video annotations, and live webcam feeds.
* Displays BGR visual box overlays and real-time counter statistics.

### 7.3 Containerization (`Dockerfile`)
The Streamlit application is fully dockerized. Using a Debian-slim base image with OpenCV system libraries pre-configured, it can be launched anywhere via:
```bash
docker-compose up --build
```

---

## 8. Conclusions & Next Steps
We successfully built and verified a complete crop and weed detection pipeline. Even with minimal CPU training (3 epochs), the model achieved an mAP@50 of **75.85%**, showing strong capability.

### Recommended Next Steps for Production:
1. **GPU Scale-up**: Retrain the model on a GPU for 100 epochs to maximize recall and precision.
2. **Temporal Tracking**: Implement Kalman Filters or multi-object trackers (like ByteTrack) on video inputs to prevent box flickering across frames.
3. **Edge Deployment**: Convert the PyTorch/Ultralytics weights (`best.pt`) to TensorRT or ONNX formats to run efficiently on Jetson Nano edge microcontrollers on spray robots.
