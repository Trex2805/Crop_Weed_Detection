# 🌱 Crop & Weed AI Detection System

This repository contains a complete, end-to-end Machine Learning pipeline for detecting crops (sesame) and weeds in images. It utilizes the **YOLOv8** deep learning architecture for real-time object detection, enabling targeted herbicide application to reduce chemical waste, protect sesame crops, and improve agricultural sustainability.

This project was built as part of the **UpSkills Internship** program.

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [Dataset Structure](#-dataset-structure)
3. [Pipeline Components](#-pipeline-components)
4. [Installation & Setup](#-installation--setup)
5. [Usage Guide](#-usage-guide)
6. [Model Performance Results](#-model-performance-results)
7. [Docker Deployment](#-docker-deployment)
8. [Project Architecture](#-project-architecture)

---

## 🌟 Project Overview
* **Goal**: Build an AI system to accurately detect sesame crops vs weeds in agricultural fields.
* **Aim**: Reduce environmental impact and save pesticide costs by enabling selective spraying on weed regions rather than broadcasting chemicals over crops.
* **Classes**:
  * **Class 0: Crop (Sesame)** - Green, organized row plantings.
  * **Class 1: Weed (Wild herbs)** - Reddish/brownish/greenish scattered weeds on bare soil.
* **Dataset**: 1,300 high-resolution color images annotated in YOLO format.

---

## 📁 Dataset Structure
The dataset has been organized using a 70% Train, 15% Validation, and 15% Test split:
```
dataset/
├── data.yaml          # YOLOv8 dataset configuration file
├── train/
│   ├── images/        # 909 training images (512x512)
│   └── labels/        # YOLO annotation files (.txt)
├── valid/
│   ├── images/        # 195 validation images
│   └── labels/        # YOLO annotation files (.txt)
└── test/
    ├── images/        # 196 test images
    └── labels/        # YOLO annotation files (.txt)
```

---

## ⚙️ Pipeline Components
The project comprises modular Python scripts in the `src/` directory:
1. **Data Prep (`src/data_prep.py`)**: Unzips raw files, cleans bounding box annotations (coordinates normalized & clipped to `[0,1]`), performs split, and generates `data.yaml`.
2. **EDA (`src/eda.py`)**: Computes dataset balance statistics and outputs visualization plots (class balance, box size distributions, aspect ratios, spatial density heatmaps, sample overlays) to `reports/figures/`.
3. **Training (`src/train.py`)**: Launches training of a custom YOLOv8 model using pre-trained weights (`yolov8n.pt` or `yolov8s.pt`) with customizable parameters.
4. **Evaluation (`src/evaluate.py`)**: Computes Precision, Recall, F1, and mAP metrics on the test set; saves validation plots and compiles side-by-side ground truth vs predictions under `reports/error_analysis/` for error analysis.
5. **OpenCV Inference (`src/inference.py`)**: Command-line visual detector supporting image, video, directory, and live webcam feeds.
6. **Streamlit App (`src/app.py`)**: A premium visual dashboard providing interactive image/video uploads, threshold sliders, statistics, and full EDA/performance reports.

---

## 🛠️ Installation & Setup

### Prerequisites
* Python 3.11 (recommended for stability with PyTorch/Ultralytics packages)
* Git

### Local Installation
1. Clone this repository:
   ```bash
   git clone <your-repository-url>
   cd Crop_Weed_Dataset
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

3. Activate the virtual environment:
   * **Windows**:
     ```powershell
     .\venv\Scripts\activate
     ```
   * **Linux/macOS**:
     ```bash
     source venv/bin/activate
     ```

4. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Usage Guide

### 1. Data Extraction & Splitting
Extract and split the dataset:
```bash
python src/data_prep.py
```

### 2. Exploratory Data Analysis (EDA)
Run statistics and generate visualization plots:
```bash
python src/eda.py
```

### 3. Model Training
Train a YOLOv8 nano model (specify epochs and batch size as desired):
```bash
python src/train.py --epochs 15 --batch 16 --model yolov8n.pt
```

### 4. Model Evaluation
Evaluate the trained model weights (`models/best.pt`) on the test set:
```bash
python src/evaluate.py
```

### 5. OpenCV Inference CLI
Run detection on a custom image or video file:
* **Image**:
  ```bash
  python src/inference.py --source dataset/test/images/agri_0_7716.jpeg
  ```
* **Video**:
  ```bash
  python src/inference.py --source path/to/video.mp4
  ```
* **Webcam**:
  ```bash
  python src/inference.py --source webcam
  ```

### 6. Interactive Streamlit Web App
Launch the web interface locally:
```bash
streamlit run src/app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser to interact with the application.

---

## 📊 Model Performance Results
Evaluating the model on the test split yielded the following metrics:
* **Precision**: 78.96%
* **Recall**: 71.06%
* **F1-Score**: 74.80%
* **mAP@50**: 75.85%
* **mAP@50-95**: 42.98%

Class-wise performance breakdown:
* **Crops (Sesame)**: mAP50 = 75.50%
* **Weeds (Wild herbs)**: mAP50 = 76.20%

Detailed logs and evaluation matrices (e.g. Confusion Matrix, PR curve) are saved in the `reports/` folder.

---

## 🐳 Docker Deployment
You can run the Streamlit web application inside a container.

1. Build the Docker image:
   ```bash
   docker build -t crop-weed-detection-app .
   ```

2. Run the container:
   ```bash
   docker run -p 8501:8501 crop-weed-detection-app
   ```

Alternatively, run using **Docker Compose**:
```bash
docker-compose up --build
```
The application will be accessible at [http://localhost:8501](http://localhost:8501).

---

## 📐 Project Architecture
```
Crop_Weed_Dataset/
├── dataset/                     # Dataset storage (Train/Val/Test)
│   ├── data.yaml                # YOLOv8 configuration
│   └── Project5_Ag_Crop...zip   # Original dataset zip
├── models/                      # Saved weights (best.pt)
├── src/                         # Python pipeline code
│   ├── data_prep.py             # Data clean & split
│   ├── eda.py                   # Exploratory analysis
│   ├── train.py                 # YOLOv8 training loop
│   ├── evaluate.py              # Test set evaluation
│   ├── inference.py             # OpenCV inference CLI
│   └── app.py                   # Streamlit Web App
├── reports/                     # Output statistics and graphs
│   ├── figures/                 # Performance & EDA curves
│   └── error_analysis/          # Comparison images
├── Dockerfile                   # Docker configuration
├── docker-compose.yml           # Docker Compose launcher
├── requirements.txt             # Python packages list
├── .dockerignore                # Exclusions for Docker contexts
├── .gitignore                   # Exclusions for Git repositories
└── README.md                    # Project manual
```
