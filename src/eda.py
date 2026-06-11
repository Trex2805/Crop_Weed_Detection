import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

def run_eda():
    print("=== Starting Exploratory Data Analysis ===")
    
    # Paths
    project_root = Path(__file__).resolve().parent.parent
    dataset_dir = project_root / "dataset"
    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Class names mapping
    class_map = {0: "crop", 1: "weed"}
    
    splits = ["train", "valid", "test"]
    bbox_records = []
    image_records = []
    
    # 1. Gather stats from splits
    for split in splits:
        images_dir = dataset_dir / split / "images"
        labels_dir = dataset_dir / split / "labels"
        
        if not images_dir.exists() or not labels_dir.exists():
            print(f"Warning: {split} data directory not found. Run data_prep.py first.")
            return
            
        image_files = sorted(list(images_dir.glob("*.jpeg")) + list(images_dir.glob("*.jpg")))
        print(f"Analyzing {split} split: {len(image_files)} images found.")
        
        for img_path in image_files:
            # Record image stats
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
            except Exception as e:
                width, height = 512, 512 # Fallback
                
            image_records.append({
                "split": split,
                "image_name": img_path.name,
                "width": width,
                "height": height
            })
            
            # Read label file
            label_path = labels_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                with open(label_path, 'r', encoding='utf-8') as lf:
                    lines = lf.readlines()
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) == 5:
                        cls_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        box_width = float(parts[3])
                        box_height = float(parts[4])
                        
                        bbox_records.append({
                            "split": split,
                            "image_name": img_path.name,
                            "class_id": cls_id,
                            "class_name": class_map.get(cls_id, f"Unknown ({cls_id})"),
                            "x_center": x_center,
                            "y_center": y_center,
                            "width": box_width,
                            "height": box_height,
                            "area": box_width * box_height,
                            "aspect_ratio": box_width / (box_height + 1e-6)
                        })
                        
    # Convert records to DataFrames
    df_bbox = pd.DataFrame(bbox_records)
    df_img = pd.DataFrame(image_records)
    
    if df_bbox.empty:
        print("No labels found. EDA plots cannot be generated.")
        return
        
    print("\n--- Dataset Summary Statistics ---")
    print(f"Total images analyzed: {len(df_img)}")
    print(f"Total annotations found: {len(df_bbox)}")
    print("\nInstances per split:")
    print(df_img["split"].value_counts())
    print("\nBounding boxes per class across entire dataset:")
    print(df_bbox["class_name"].value_counts())
    
    # Save CSV reports
    summary_report = f"""# Crop and Weed Detection Dataset EDA Summary

- **Total Images**: {len(df_img)}
- **Total Bounding Boxes**: {len(df_bbox)}

## Split Distribution:
{df_img['split'].value_counts().to_markdown()}

## Class Instance Counts:
{df_bbox['class_name'].value_counts().to_markdown()}

## Bounding Box Statistics:
{df_bbox[['width', 'height', 'area', 'aspect_ratio']].describe().to_markdown()}
"""
    with open(reports_dir / "eda_summary.md", 'w', encoding='utf-8') as rf:
        rf.write(summary_report)
        
    # --- Generate Plots ---
    sns.set_theme(style="whitegrid")
    
    # Plot 1: Class Balance per Split
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df_bbox, x="split", hue="class_name", palette=["#2ecc71", "#e74c3c"])
    plt.title("Class Distribution per Split (Train/Val/Test)", fontsize=14, pad=15)
    plt.xlabel("Split", fontsize=12)
    plt.ylabel("BBox Count", fontsize=12)
    plt.tight_layout()
    plt.savefig(figures_dir / "class_distribution_per_split.png", dpi=300)
    plt.close()
    
    # Plot 2: Bounding Box Size Distribution
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    sns.histplot(data=df_bbox, x="width", hue="class_name", multiple="stack", palette=["#2ecc71", "#e74c3c"], bins=30)
    plt.title("Relative Bounding Box Widths", fontsize=12)
    plt.xlabel("Normalized Width")
    
    plt.subplot(1, 2, 2)
    sns.histplot(data=df_bbox, x="height", hue="class_name", multiple="stack", palette=["#2ecc71", "#e74c3c"], bins=30)
    plt.title("Relative Bounding Box Heights", fontsize=12)
    plt.xlabel("Normalized Height")
    plt.tight_layout()
    plt.savefig(figures_dir / "bbox_size_distribution.png", dpi=300)
    plt.close()
    
    # Plot 3: Bounding Box Center Density Heatmap (Spatial Distribution)
    plt.figure(figsize=(10, 5))
    for i, cls in enumerate(["crop", "weed"]):
        plt.subplot(1, 2, i+1)
        sub_df = df_bbox[df_bbox["class_name"] == cls]
        # Heatmap of coordinates
        if len(sub_df) > 1:
            sns.kdeplot(data=sub_df, x="x_center", y="y_center", fill=True, cmap="Greens" if cls == "crop" else "Reds", thresh=0.05, levels=10)
        plt.xlim(0, 1)
        plt.ylim(1, 0) # Flip y-axis to match image coordinates (origin top-left)
        plt.title(f"{cls.capitalize()} Spatial Density Heatmap", fontsize=12)
        plt.xlabel("X Center")
        plt.ylabel("Y Center")
    plt.tight_layout()
    plt.savefig(figures_dir / "bbox_spatial_heatmap.png", dpi=300)
    plt.close()

    # Plot 4: Box Plot of Aspect Ratios and Areas
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    sns.boxplot(data=df_bbox, x="class_name", y="area", palette=["#2ecc71", "#e74c3c"])
    plt.title("Normalized Box Area by Class", fontsize=12)
    plt.ylabel("Relative Area (width * height)")
    
    plt.subplot(1, 2, 2)
    sns.boxplot(data=df_bbox, x="class_name", y="aspect_ratio", palette=["#2ecc71", "#e74c3c"])
    plt.yscale('log') # Log scale because ratios can have extreme outliers
    plt.title("Box Aspect Ratio (W/H) by Class", fontsize=12)
    plt.ylabel("Aspect Ratio (Log Scale)")
    plt.tight_layout()
    plt.savefig(figures_dir / "bbox_area_aspect_ratio_boxplots.png", dpi=300)
    plt.close()

    # 2. Plot Sample Images with Bounding Box Overlays
    train_images_dir = dataset_dir / "train" / "images"
    train_labels_dir = dataset_dir / "train" / "labels"
    train_images = list(train_images_dir.glob("*.jpeg")) + list(train_images_dir.glob("*.jpg"))
    
    if train_images:
        # Select 6 random images
        np.random.seed(42)
        sample_imgs = np.random.choice(train_images, min(6, len(train_images)), replace=False)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for idx, img_path in enumerate(sample_imgs):
            img = Image.open(img_path)
            draw = ImageDraw.Draw(img)
            
            # Read matching labels
            lbl_path = train_labels_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                w, h = img.size
                with open(lbl_path, 'r', encoding='utf-8') as lf:
                    for line in lf.readlines():
                        parts = line.strip().split()
                        if len(parts) == 5:
                            cls_id = int(parts[0])
                            xc, yc, bw, bh = map(float, parts[1:])
                            
                            # Convert relative YOLO to absolute box coordinates
                            xmin = int((xc - bw/2) * w)
                            ymin = int((yc - bh/2) * h)
                            xmax = int((xc + bw/2) * w)
                            ymax = int((yc + bh/2) * h)
                            
                            # Color: Green for Crop, Red for Weed
                            color = "#2ecc71" if cls_id == 0 else "#e74c3c"
                            label = "Crop" if cls_id == 0 else "Weed"
                            
                            # Draw rectangle
                            draw.rectangle([xmin, ymin, xmax, ymax], outline=color, width=4)
                            # Draw label background
                            draw.rectangle([xmin, ymin - 15, xmin + 45, ymin], fill=color)
                            draw.text((xmin + 2, ymin - 15), label, fill="white")
            
            axes[idx].imshow(img)
            axes[idx].set_title(img_path.name, fontsize=10)
            axes[idx].axis("off")
            
        # Hide any unused axes
        for i in range(len(sample_imgs), len(axes)):
            axes[i].axis("off")
            
        plt.tight_layout()
        plt.savefig(figures_dir / "dataset_samples_overlay.png", dpi=300)
        plt.close()
        
    print(f"EDA plots saved to {figures_dir}")
    print("=== Exploratory Data Analysis Completed successfully! ===")

if __name__ == "__main__":
    run_eda()
