import os
import argparse
import cv2
from pathlib import Path
from ultralytics import YOLO

def run_inference():
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on images or videos using OpenCV")
    parser.add_argument("--source", type=str, required=True, help="Path to image, video, directory, or 'webcam'")
    parser.add_argument("--weights", type=str, default="models/best.pt", help="Path to trained YOLOv8 model weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--save-dir", type=str, default="reports/predictions", help="Directory to save visual output")
    parser.add_argument("--show", action="store_true", help="Show output in window (OpenCV imshow)")
    args = parser.parse_args()
    
    print("=== Starting OpenCV Inference Script ===")
    
    # Paths
    project_root = Path(__file__).resolve().parent.parent
    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = project_root / weights_path
        
    save_dir = Path(args.save_dir)
    if not save_dir.is_absolute():
        save_dir = project_root / save_dir
        
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Check weights
    if not weights_path.exists():
        print(f"Error: YOLO weights not found at {weights_path}")
        return
        
    # Load model
    print(f"Loading YOLOv8 model: {weights_path}")
    model = YOLO(str(weights_path))
    
    # Handle source
    source_path = args.source
    is_webcam = source_path.lower() == "webcam" or source_path.isdigit()
    
    # Color definition (BGR for OpenCV): Green for crop, Red for weed
    colors = {0: (0, 255, 0), 1: (0, 0, 255)}
    class_names = {0: "Crop", 1: "Weed"}
    
    def process_frame(frame, detections):
        crop_count = 0
        weed_count = 0
        
        for box in detections.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            
            # Keep count
            if cls_id == 0:
                crop_count += 1
            elif cls_id == 1:
                weed_count += 1
                
            # Coordinates
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy
            
            color = colors.get(cls_id, (255, 0, 0))
            name = class_names.get(cls_id, f"Class {cls_id}")
            label = f"{name} {conf:.2f}"
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            # Draw label box
            tf = max(1, int(1)) # Font scale
            t_size = cv2.getTextSize(label, 0, fontScale=0.5, thickness=1)[0]
            c2 = x1 + t_size[0], y1 - t_size[1] - 3
            cv2.rectangle(frame, (x1, y1), c2, color, -1, cv2.LINE_AA) # Filled rectangle
            cv2.putText(frame, label, (x1, y1 - 2), 0, 0.5, [255, 255, 255], thickness=1, lineType=cv2.LINE_AA)
            
        # Draw counts on top left corner
        count_text = f"Crops: {crop_count} | Weeds: {weed_count}"
        cv2.rectangle(frame, (10, 10), (280, 45), (0, 0, 0), -1)
        cv2.putText(frame, count_text, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame, crop_count, weed_count

    # Check if input is video or webcam
    if is_webcam or source_path.endswith((".mp4", ".avi", ".mov", ".mkv")):
        source_idx = int(source_path) if source_path.isdigit() else (0 if source_path.lower() == "webcam" else source_path)
        cap = cv2.VideoCapture(source_idx)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source: {source_path}")
            return
            
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        
        # Output video writer
        out_video_path = save_dir / "output_detection.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))
        
        print(f"Processing video/webcam. Press 'q' to exit. Output will be saved to {out_video_path}")
        
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Run YOLO
            res = model.predict(source=frame, conf=args.conf, verbose=False)[0]
            
            # Overlay predictions
            frame_annotated, crops, weeds = process_frame(frame, res)
            
            # Save frame
            out_writer.write(frame_annotated)
            
            # Show window if requested
            if args.show:
                cv2.imshow("Crop & Weed Detection (YOLOv8)", frame_annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
            frame_idx += 1
            if frame_idx % 30 == 0:
                print(f"Processed {frame_idx} frames... Detected {crops} crops, {weeds} weeds in current frame.")
                
        cap.release()
        out_writer.release()
        if args.show:
            cv2.destroyAllWindows()
        print(f"Video inference completed! Saved to {out_video_path}")
        
    else:
        # Source is a directory of images or single image
        p = Path(source_path)
        if not p.is_absolute():
            p = project_root / p
            
        image_files = []
        if p.is_dir():
            image_files = sorted(list(p.glob("*.jpeg")) + list(p.glob("*.jpg")) + list(p.glob("*.png")))
            print(f"Found {len(image_files)} images in directory: {p}")
        elif p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            image_files = [p]
        else:
            print(f"Error: Invalid source path {p}")
            return
            
        for img_path in image_files:
            frame = cv2.imread(str(img_path))
            if frame is None:
                print(f"Warning: Could not read image: {img_path}")
                continue
                
            res = model.predict(source=frame, conf=args.conf, verbose=False)[0]
            frame_annotated, crops, weeds = process_frame(frame, res)
            
            dest_path = save_dir / f"pred_{img_path.name}"
            cv2.imwrite(str(dest_path), frame_annotated)
            print(f"Processed {img_path.name}: Crops={crops}, Weeds={weeds}. Saved to {dest_path}")
            
            if args.show:
                cv2.imshow("Crop & Weed Detection", frame_annotated)
                cv2.waitKey(0)
                
        if args.show:
            cv2.destroyAllWindows()
            
    print("=== OpenCV Inference Pipeline Completed successfully! ===")

if __name__ == "__main__":
    run_inference()
