import os
import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO
import torch

def train_model():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on Crop and Weed Dataset")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Pretrained YOLO model (e.g. yolov8n.pt, yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for training")
    parser.add_argument("--imgsz", type=int, default=512, help="Image size")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    args = parser.parse_args()
    
    print("=== Starting YOLOv8 Model Training ===")
    
    # Paths
    project_root = Path(__file__).resolve().parent.parent
    data_yaml_path = project_root / "dataset" / "data.yaml"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    if not data_yaml_path.exists():
        print(f"Error: {data_yaml_path} does not exist. Run data_prep.py first.")
        return
        
    # Check GPU availability
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} (CUDA available: {torch.cuda.is_available()})")
    
    # 1. Load YOLO model
    print(f"Loading pre-trained model: {args.model}")
    model = YOLO(args.model)
    
    # 2. Run training
    print(f"Training parameters: epochs={args.epochs}, batch={args.batch}, imgsz={args.imgsz}, lr0={args.lr0}")
    
    results = model.train(
        data=str(data_yaml_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        device=device,
        project=str(models_dir),
        name="crop_weed_yolov8",
        exist_ok=True,
        plots=True # Save training curves & samples
    )
    
    print("Training finished!")
    
    # 3. Save weights to a standard path
    trained_best_weights = models_dir / "crop_weed_yolov8" / "weights" / "best.pt"
    final_best_path = models_dir / "best.pt"
    
    if trained_best_weights.exists():
        shutil.copy(trained_best_weights, final_best_path)
        print(f"Saved best model weights to {final_best_path}")
    else:
        print(f"Warning: Best model weights not found at {trained_best_weights}")
        
    print("=== Model Training Pipeline Completed successfully! ===")

if __name__ == "__main__":
    train_model()
