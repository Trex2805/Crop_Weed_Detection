import os
import shutil
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
from PIL import Image, ImageDraw

def run_evaluation():
    print("=== Starting Model Evaluation & Error Analysis ===")
    
    # Paths
    project_root = Path(__file__).resolve().parent.parent
    data_yaml_path = project_root / "dataset" / "data.yaml"
    model_path = project_root / "models" / "best.pt"
    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures"
    error_analysis_dir = reports_dir / "error_analysis"
    
    figures_dir.mkdir(parents=True, exist_ok=True)
    error_analysis_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Check if model exists
    if not model_path.exists():
        print(f"Error: Model weights not found at {model_path}. Please train the model first.")
        return
        
    print(f"Loading best trained model: {model_path}")
    model = YOLO(model_path)
    
    # 2. Run validation on the test split
    print("Running validation on the test set...")
    metrics = model.val(
        data=str(data_yaml_path),
        split="test",
        project=str(reports_dir),
        name="test_evaluation",
        exist_ok=True
    )
    
    # 3. Print main evaluation metrics
    print("\n--- Test Set Performance Metrics ---")
    precision = metrics.box.mp
    recall = metrics.box.mr
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    map50 = metrics.box.map50
    map95 = metrics.box.map
    
    print(f"Mean Precision (mp): {precision:.4f}")
    print(f"Mean Recall (mr):    {recall:.4f}")
    print(f"F1-Score:            {f1:.4f}")
    print(f"mAP@50:              {map50:.4f}")
    print(f"mAP@50-95:           {map95:.4f}")
    
    # Write report metrics to file
    eval_report = f"""# YOLOv8 Model Evaluation Metrics (Test Split)

## Overall Performance:
- **Precision**: {precision:.5f}
- **Recall**: {recall:.5f}
- **F1-Score**: {f1:.5f}
- **mAP@50**: {map50:.5f}
- **mAP@50-95**: {map95:.5f}

## Class-wise Performance:
- **Crop**: Precision={metrics.box.p[0]:.4f}, Recall={metrics.box.r[0]:.4f}, mAP50={metrics.box.ap50[0]:.4f}
- **Weed**: Precision={metrics.box.p[1]:.4f}, Recall={metrics.box.r[1]:.4f}, mAP50={metrics.box.ap50[1]:.4f}
"""
    with open(reports_dir / "evaluation_metrics.md", 'w', encoding='utf-8') as rf:
        rf.write(eval_report)
        
    # Copy generated evaluation figures (Confusion Matrix, curves) to figures directory
    eval_run_dir = reports_dir / "test_evaluation"
    
    copied_files = []
    figures_to_copy = [
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "F1_Curve.png",
        "PR_Curve.png",
        "P_Curve.png",
        "R_Curve.png",
        "val_batch0_labels.jpg",
        "val_batch0_pred.jpg"
    ]
    
    for fig_name in figures_to_copy:
        src_fig = eval_run_dir / fig_name
        if src_fig.exists():
            dest_fig = figures_dir / fig_name
            shutil.copy(src_fig, dest_fig)
            copied_files.append(fig_name)
            
    print(f"Copied evaluation plots to figures directory: {copied_files}")
    
    # 4. Error Analysis (False Positives and False Negatives Visualization)
    print("Performing visual Error Analysis...")
    
    test_images_dir = project_root / "dataset" / "test" / "images"
    test_labels_dir = project_root / "dataset" / "test" / "labels"
    test_images = sorted(list(test_images_dir.glob("*.jpeg")) + list(test_images_dir.glob("*.jpg")))
    
    # Let's inspect some detections to find errors
    error_count = 0
    max_saved_errors = 5
    
    for img_path in test_images[:30]: # Look at first 30 test images for errors
        if error_count >= max_saved_errors:
            break
            
        # Get Ground Truth (GT)
        gt_boxes = []
        lbl_path = test_labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            with open(lbl_path, 'r', encoding='utf-8') as lf:
                for line in lf.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        gt_boxes.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
                        
        # Run Predict
        res = model.predict(source=str(img_path), verbose=False)[0]
        pred_boxes = []
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            # box coordinates xywh normalized
            xywhn = box.xywhn[0].tolist()
            pred_boxes.append((cls_id, conf, xywhn[0], xywhn[1], xywhn[2], xywhn[3]))
            
        # Let's find matches or mismatches
        # Mismatches include: class mismatch, or missed items (False Negatives), or extra items (False Positives)
        # We will count detections as errors if prediction count != GT count or class doesn't match
        is_error = False
        
        # Simple heuristic: mismatch in count or poor confidence predictions
        if len(gt_boxes) != len(pred_boxes):
            is_error = True
        else:
            # Check if classes match roughly
            gt_classes = sorted([box[0] for box in gt_boxes])
            pred_classes = sorted([box[0] for box in pred_boxes])
            if gt_classes != pred_classes:
                is_error = True
                
        if is_error:
            # Generate side-by-side Ground Truth vs Prediction
            img_pil = Image.open(img_path)
            w, h = img_pil.size
            
            # Ground truth visualization
            img_gt = img_pil.copy()
            draw_gt = ImageDraw.Draw(img_gt)
            for cls_id, xc, yc, bw, bh in gt_boxes:
                xmin = int((xc - bw/2) * w)
                ymin = int((yc - bh/2) * h)
                xmax = int((xc + bw/2) * w)
                ymax = int((yc + bh/2) * h)
                color = "#2ecc71" if cls_id == 0 else "#e74c3c"
                label = "Crop" if cls_id == 0 else "Weed"
                draw_gt.rectangle([xmin, ymin, xmax, ymax], outline=color, width=4)
                draw_gt.rectangle([xmin, ymin - 15, xmin + 45, ymin], fill=color)
                draw_gt.text((xmin + 2, ymin - 15), label, fill="white")
                
            # Prediction visualization
            img_pred = img_pil.copy()
            draw_pred = ImageDraw.Draw(img_pred)
            for cls_id, conf, xc, yc, bw, bh in pred_boxes:
                xmin = int((xc - bw/2) * w)
                ymin = int((yc - bh/2) * h)
                xmax = int((xc + bw/2) * w)
                ymax = int((yc + bh/2) * h)
                color = "#2ecc71" if cls_id == 0 else "#e74c3c"
                label = f"{'Crop' if cls_id == 0 else 'Weed'} {conf:.2f}"
                draw_pred.rectangle([xmin, ymin, xmax, ymax], outline=color, width=4)
                draw_pred.rectangle([xmin, ymin - 15, xmin + 70, ymin], fill=color)
                draw_pred.text((xmin + 2, ymin - 15), label, fill="white")
                
            # Combine side-by-side
            combined = Image.new('RGB', (w * 2, h))
            combined.paste(img_gt, (0, 0))
            combined.paste(img_pred, (w, 0))
            
            draw_combined = ImageDraw.Draw(combined)
            # Add labels at the top
            draw_combined.rectangle([0, 0, 150, 30], fill="black")
            draw_combined.text((10, 8), "GROUND TRUTH", fill="white")
            draw_combined.rectangle([w, 0, w + 150, 30], fill="black")
            draw_combined.text((w + 10, 8), "PREDICTION", fill="white")
            
            combined.save(error_analysis_dir / f"error_{img_path.stem}.png")
            error_count += 1
            
    print(f"Saved {error_count} visual error analysis comparison images to {error_analysis_dir}")
    print("=== Model Evaluation and Error Analysis Completed successfully! ===")

if __name__ == "__main__":
    run_evaluation()
